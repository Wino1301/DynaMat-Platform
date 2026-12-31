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
- **rate branch does not fold back** — worst down-step in ``f_rate``
  at most 1% of the branch's own span.  ``branch_profiles`` has always
  computed this verdict; the gate simply never read it, so a rate
  branch that reversed could pass whenever the coupling term restored
  σ's ordering;
- **thermal branch softens** — ``f_temp`` endpoint ratio at most 1,
  rejecting the T*-leakage failure mode where the temperature branch
  carries the strain hardening;
- **thermal branch softens all the way** — ``f_temp`` rises at most 5%
  of its span above its own running minimum.  The endpoint ratio sees
  two points; a branch that dips and curls back up satisfies it while
  carrying a rising thermal response over the upper envelope.  The
  reading is only as good as the sweep: at the original 16 T* levels an
  early inversion confined to the first few percent of the range fell
  between samples and scored 0.0, so ``_GATE_TSTARS`` is 256 (see its
  comment).  Note the criterion still reads a *fraction of the branch's
  span*, which dilutes a small early rise on a steeply-falling branch —
  SS316 runs 421 and 484 are operator rejections that clear 5% even
  when fully resolved;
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
  shape, not its size.  Added 2026-08-11 from SS316 runs 007/008.
  Like reversal and crossings below, not judged on a coupling peaking
  at or below 1% of median stress (JC profile 2026-11-25);
- **δ does not turn around against strain** — δ retraces at most 5% of
  ``max|δ|`` along the strain axis, measured as total variation minus
  net change.  Zero for any monotone curve however strongly it bends,
  which is what the nonlinearity criterion cannot say: straight-line
  deviation scores a smooth monotone bend and an inverse parabola
  alike;
- **the per-rate δ bands do not cross** — no pair of rate levels may
  have its signed δ curves cross along strain, at a 2%-of-peak
  clearance so a near-touch is not a crossing.  The rate-ordering
  criterion reads the same defect one adjacent step at a time and on
  ``|δ|``; a pair that separates, crosses and re-crosses without any
  single step falling far is invisible to it;
- **δ is not a knee patch** — at most 10% of δ's travel along strain
  may happen below ε = 0.01, swept from the loading window's own start
  rather than the 0.02 mesh floor.  Where the elastic line meets the
  flow stress inside the window (ε ≈ 0.009 on Al7075-T6), the knee is
  too sharp for the separable branches and δ takes the shape of a
  stress-strain curve instead of a near-linear correction.  Added
  2026-11-06 from the Al7075-T6 review (runs 063/016/010/071);
- **the backbone carries the rate response** — at least half of σ's
  rise across the rate sweep must come from the separable backbone
  rather than from δ.  Nothing above asks this: the rate-spread
  criterion is measured on σ, which already contains δ, so a run whose
  ``f_rate`` has gone flat can still show a healthy spread;
- **the backbone carries the hardening** — the strain-axis companion,
  and what ``f_eps`` monotonicity cannot say.  A monotone ``f_eps``
  asserts the branch rises, not that it rises *enough* to be the
  hardening.  Not gated on a flat flow curve (no rate level rising more
  than 20% of median stress along strain), where there is no hardening
  to attribute;
- **the head reproduces the data** — the analytic head's median offset
  from the data may exceed 10% of the median observed stress in at
  most half the tests.  The one criterion that reads the card instead
  of the NN surface, and the only one a network collapsed onto its
  head cannot pass by construction: a JC head is separable and
  monotone, so every shape criterion above clears it wherever it sits.
  Added 2026-11-12 from the Al7075-T6 elastic-cap campaign, where 35
  of 100 gate-passing heads sat in a corridor corner 73-193 MPa off
  the data, so the forward problem missed at almost every rate.  The
  signed median offset is reported alongside;
- **coupling swing** (report-only) — the δ table's worst ``max - min``
  across rates, where run 013's inversions hid.  Magnitude only; the
  gates above judge δ's *role*, *shape* and *ordering*, and the two
  attribution criteria judge what is left for the backbone;
- **the forward solver tracks the rate** (report-only, the four
  ``solver_*`` values) — each test re-solved from rest at its own
  mean rate, as the Forward Predictions page solves it, and compared
  against the test: the median RMSE, the fastest quartile's RMSE over
  the rest's, and the rate trend of the signed miss in an early and a
  late strain band.  Added 2026-12-14 from the operator's reading of
  the Al7075-T6 scaling-form pilot, where the solver falls short at
  the higher rates.  Not gated until a pilot shows what separates the
  runs: on every arm so far the early trend reads the head's C.

The boolean conjunction of the gated criteria is ``gate_passed`` —
the ensemble-merge acceptance flag: a member failing it is a failed
optimisation, not an alternative calibration, and taking a median
over it would corrupt both the consensus and the IQR.

Thresholds are imported from the trainer's ``_CLEAN_*`` constants so
the latch that *captures* a clean epoch and the gate that *certifies*
it can never disagree on what "clean" means.

The probe mesh mirrors the trainer's construction: strains linspaced
from the probe floor to the windowed maximum, rates geomspaced across
the run's own trained rate box as stored in the checkpoint (by default
the sustained-rate envelope — the slowest test's median in-window rate
up to the pooled maximum — or lower when the operator widened the Input
Domain; pre-2026-08-06 checkpoints clamped at 1 /s fall back to the
sustained envelope), and T* read off the pooled
(strain, T*) trajectory — on SHPB data T* is over 99% explained by
strain alone (campaign §4.5).  The elastic cap is deliberately **not**
applied: the gate certifies the same surface the latch probed, and the
latch runs uncapped.

Ontology Terms
--------------
The result maps onto the twenty-three ``dqv:Metric`` individuals of
``dyn:SurfacePhysicalityDimension`` (``jc_calibration_individuals.ttl``):

- ``dyn:SurfaceRateInversionMetric`` — ``rate_inversions``
- ``dyn:SurfaceInversionDepthMetric`` — ``max_inversion_depth_mpa``
- ``dyn:SurfaceRateSpreadMetric`` — ``rate_spread_frac``
- ``dyn:SurfaceFEpsMonotoneMetric`` — ``f_eps_monotone``
- ``dyn:SurfaceFRateMonotoneMetric`` — ``f_rate_fall``
- ``dyn:SurfaceFTempDirectionMetric`` — ``f_temp_ratio``
- ``dyn:SurfaceFTempReboundMetric`` — ``f_temp_rebound``
- ``dyn:SurfaceDeltaSwingMetric`` — ``delta_swing_mpa``
- ``dyn:SurfaceDeltaDominanceMetric`` — ``delta_dominance``
- ``dyn:SurfaceDeltaNonlinearityMetric`` — ``delta_nonlinearity``
- ``dyn:SurfaceDeltaRateOrderMetric`` — ``delta_rate_order``
- ``dyn:SurfaceDeltaStrainReversalMetric`` — ``delta_strain_reversal``
- ``dyn:SurfaceDeltaBandCrossingMetric`` — ``delta_band_crossings``
- ``dyn:SurfaceDeltaKneeShareMetric`` — ``delta_knee_share``
- ``dyn:SurfaceBackboneRateShareMetric`` — ``backbone_rate_share``
- ``dyn:SurfaceBackboneStrainShareMetric`` — ``backbone_strain_share``
- ``dyn:SurfaceForwardBiasShareMetric`` — ``forward_bias_share``
- ``dyn:SurfaceForwardBiasMetric`` — ``forward_bias_mpa``
- ``dyn:SurfaceSolverRMSEMetric`` — ``solver_rmse_mpa``
- ``dyn:SurfaceSolverFastRMSERatioMetric`` — ``solver_fast_rmse_ratio``
- ``dyn:SurfaceSolverEarlyRateTrendMetric`` — ``solver_early_rate_trend``
- ``dyn:SurfaceSolverLateRateTrendMetric`` — ``solver_late_rate_trend``
- ``dyn:SurfaceGateMetric`` — ``gate_passed``

The URI mapping itself is owned by
:data:`dynamat.models.calibration.io.quality_metrics.QUALITY_METRICS`,
which every card writer reads these values through, out of the
assessment summary under ``surface_``-prefixed keys.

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

``docs/SURFACE_PHYSICALITY_GATE.md`` is the experimental record behind
every threshold here: which run forced each criterion, the ideas that
were tried and refuted, the known blind spots, and the re-scoring rule
for a profile change.

Public API
----------
- :func:`evaluate_surface_gate`
- :class:`SurfaceGateResult`
- :func:`profile_individual_uri` / :func:`profile_from_individual_uri`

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

The branch-shape and δ-ordering criteria were added later the same day,
after the operator reviewed the surfaces of all 18 runs that passed the
nine-criterion gate across a 174-run campaign and rejected 6 of them.
Each rejection named a shape no criterion was reading: ``f_temp``
curling back up (029, 092, 148), ``f_rate`` folding back (066), δ
turning around against strain (011, 046) and the per-rate δ bands
crossing (029, 148).  Every one is a *shape* defect on a surface whose
*magnitudes* were already acceptable, which is the recurring pattern —
the first six criteria bound how big each term is, and it took three
rounds of operator review to bound where each term goes.

A caution on run numbers.  Those cited above (001-008) are the
pre-renumber clean-restart set.  After the 2026-08-11 review the
surviving runs were compacted into the free low slots, so run folders
003-010 on disk today are the former 009/043/087/093/103/123/156/159
and no longer the runs these notes describe.  The numbers here are
historical labels for the measurements, not paths to fetch.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import numpy as np
import torch

from ..core.training import (
    _CLEAN_MIN_SPREAD,
    _CLEAN_PROBE_STRAIN_FLOOR,
    _CLEAN_SPREAD_STRAIN,
    _sustained_rate_box,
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

#: Rate levels of the gate mesh (geomspaced across the sustained-rate
#: envelope).  12 levels resolves ordering defects the trainer's 8-level
#: probe can step over.
_GATE_RATES = 12

#: T* levels for the ``f_temp`` branch sweep.  Raised 16 -> 256 on
#: 2026-08-14: at 16 the sweep stepped straight over early thermal
#: inversions living in the first 1-3% of the T* range, and
#: ``f_temp_rebound`` read exactly 0.0 for branches the operator
#: rejected on sight.  SS316 run 421 scored 0.00000 at 16 levels and
#: 0.01943 once resolved; run 017 went 0.01866 -> 0.05521, crossing
#: ``_F_TEMP_REBOUND_MAX``.  The reading is converged by 128 levels and
#: flat to 2048 (017: 0.05516 / 0.05535 / 0.05535 at 128 / 512 / 2048),
#: so 256 sits clear of the knee without paying for the tail — the same
#: argument that set ``_GATE_RATES`` above the trainer's 8-level probe.
#: One extra no_grad branch forward; the mesh forward is unaffected.
_GATE_TSTARS = 256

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

#: Coupling size, as a fraction of median stress, at or below which
#: delta's SHAPE is not judged: rate ordering, strain reversal and band
#: crossings read 0 on a coupling peaking at or below it, and knee
#: share drops the rate columns whose delta travels less than it.
#: Each is normalised by delta's own size, so on a numerically flat
#: coupling they would divide a rounding-scale defect by a
#: rounding-scale peak and manufacture a violation.  1% of stress is
#: ~10 MPa on SS316, where every run's coupling peaks at 5% of stress
#: or more (4.95% the smallest across the 72 JC and ZA runs on disk,
#: 2026-11-25), so no SS316 verdict depends on it.
#:
#: Rate ordering used this line as a FLOOR on its denominator until JC
#: profile 2026-11-25, so a negligible delta was still judged, against
#: 1% of stress.  On the Al7075-T6 cap-off campaign (2026-11-20, 250
#: runs) that failed 14 near-separable runs whose couplings peaked
#: below 1% of stress -- runs the operator accepted on review, judging
#: a correction that small too small for its shape to matter -- while
#: reversal and crossings already skipped the same couplings.  As a
#: skip, 57 of the 250 pass instead of 43; no SS316 JC or ZA verdict
#: changes.
_DELTA_NEGLIGIBLE_FRAC = 0.01

#: Strain below which the coupling term is judged to be patching the
#: elastic-plastic knee rather than correcting the plastic surface.
#: Where the elastic line E*eps meets the flow stress: ~0.009 on
#: Al7075-T6 (E 71.7 GPa, flow ~650 MPa), ~0.002-0.004 on SS316
#: (E ~193 GPa), so one fixed value sits at or above the knee of both.
_DELTA_KNEE_STRAIN = 0.01

#: Strain levels of the knee sweep, linspaced from the loading window's
#: OWN start (not the probe floor) to its maximum, plus the knee strain
#: itself.  The main mesh starts at ``_CLEAN_PROBE_STRAIN_FLOOR`` (0.02)
#: and so cannot see the knee at all.
_GATE_KNEE_STRAINS = 96

#: Ceiling on the share of delta's travel along the strain axis that
#: happens below :data:`_DELTA_KNEE_STRAIN`.  The operator's reading
#: (2026-11-06): on SS316 the per-rate delta-vs-strain curves are
#: near-linear corrections that grow steadily with strain; on the
#: Al7075-T6 campaign they have "the shape of a stress-strain curve" —
#: a steep rise through the knee, then a plateau — because a knee
#: inside the window (E*eps crosses the flow stress at ~0.009) is too
#: sharp for the separable branches and the coupling term absorbs it.
#: Runs 063/016 take it to the limit: delta is a -100..-170 MPa spike
#: at eps = 0.002 and a flat 0.5-0.7 MPa above eps = 0.01, which the
#: 0.02-floored mesh read as a near-ideal separable network (dominance
#: 0.001) and passed.
#:
#: Calibrated 2026-11-06.  A delta that travels evenly along strain
#: spends ~(0.01 - 0.002) / 0.30 = 2.7% of its travel below the knee,
#: and every SS316 run reviewed sits there: 0.004-0.034 across 27 JC
#: and 27 ZA runs, accepted and rejected alike, so the criterion
#: changes no SS316 verdict.  The operator-rejected Al7075-T6 runs read
#: 0.81-1.00 (010, 071, 063, 016).  The 100-run Al7075 campaign fills
#: the space between continuously (median 0.04, 28 above 0.25), so
#: there is no population gap to split; the ceiling is set at 3.7x the
#: even-travel share and 3x the SS316 maximum, and should be revisited
#: once intermediate Al7075 runs (0.05-0.4) have been reviewed.
_DELTA_KNEE_SHARE_MAX = 0.10

#: Tolerance on the analytic head's systematic offset from the data in
#: one test, as a fraction of the median observed stress (68 MPa on
#: Al7075-T6, where the median is 683 MPa).  Per test, the offset is
#: the median of ``sigma_head - sigma_obs`` over its in-window points
#: on the gate mesh's strain span.
#:
#: Every other criterion reads the NN surface's SHAPE, and a JC head is
#: separable and monotone by construction.  A network that collapses
#: onto its head therefore passes them all, wherever the head sits.  On
#: the Al7075-T6 elastic-cap campaign (2026-11-12) 35 of the 100
#: gate-passing runs had done exactly that: the head sat pressed into a
#: corner of the parameter corridor (typically A 558, B 148, n 0.705,
#: C 0.131 below the data; A at its upper wall above it), 73-193 MPa
#: off the data in the median test, and the NN followed it in phase 2.
#: The forward problem runs on the head, so those cards miss at almost
#: every rate.  The operator's reading: the coupling correction should
#: stay around 20-50 MPa, and over 100 MPa the forward problem
#: under-predicts.  On the 141 runs that fit the data (NN RMSE < 80
#: MPa) the median test's offset is at most 58 MPa; 10% fails none of
#: them and 102 of the 109 that do not.
_FORWARD_BIAS_FRAC = 0.10

#: Ceiling on the share of tests whose head offset exceeds
#: :data:`_FORWARD_BIAS_FRAC`.  "Under-predicts at almost every rate"
#: is a statement about the campaign, not about one trace: a head may
#: miss a single test (a scattered specimen, the edge of the rate box)
#: and still be the right card.  A majority bound fails a systematic
#: offset and tolerates scatter.  On the campaign the share is bimodal:
#: at most 0.185 on the good fits, 0.96-1.00 on 84 of the 102 runs it
#: fails.
_FORWARD_BIAS_SHARE_MAX = 0.5

#: Report-only forward-solver diagnostics (``solver_*``), added
#: 2026-12-14.  Not gated, so ``gate_passed`` and the profile versions
#: do not move.
#:
#: The operator's reading of the Al7075-T6 scaling-form pilot (Arm 2,
#: runs 291-310): on the Forward Predictions page the solver should
#: predict each strain rate's curve, and at the higher rates it falls
#: short.  No gated criterion runs the solver.  ``forward_bias_share``
#: reads the head on the *measured* trajectory, with each test's
#: measured T*, and only fails a run off by 10% of stress in most
#: tests, so a shortfall confined to the fastest tests passes it.
#:
#: These integrate the network from rest at each test's own mean rate,
#: with the solver's own adiabatic heating, as the Forward Predictions
#: page does, and compare against the test.  On Arm 2 the fastest
#: quartile's RMSE is 1.03-1.92x the rest's (median 1.58); c5 and Arm 1
#: read the same (medians 1.51 and 1.54).  Early in strain the solver falls short with rate:
#: -4.0% to -8.6% of median stress across the campaign's rate span.
#: Later it overshoots: -0.8% to +3.7%.  A whole-test average cancels
#: the two, which is why the comparison is banded.  On every arm the
#: early trend reads the head's C almost exactly (correlation 0.99
#: over 60 runs; the late one 0.87).  A threshold on it would mostly
#: be a floor on C, which then overshoots late.  They are recorded so
#: the next pilot can be judged on them before any is gated.
#:
#: Share of the gate's strain span, from its floor, read as the EARLY
#: band; the rest is the late band.  A share, not a fixed strain, so it
#: transfers between materials.  On Al7075-T6 it is ε 0.020-0.116.
_SOLVER_EARLY_BAND_FRAC = 1.0 / 3.0

#: Rate quantile at and above which a test counts as fast for the
#: solver's fast-test RMSE ratio.  On Al7075-T6 the top quartile
#: starts at 1647 /s.
_SOLVER_FAST_QUANTILE = 0.75

#: Dense-output samples per test in the solver comparison.  Every rate
#: is integrated as one fused system, so the whole comparison costs
#: about one rate's solve: 0.9 s per Al7075-T6 run on CPU.
_SOLVER_N_EVAL = 400

#: Each test's solve runs this far past its last compared strain, so
#: interpolating onto the measured strains never reads off the end.
_SOLVER_STRAIN_MARGIN = 0.02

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

#: Net stress rise along the strain axis, as a fraction of median
#: stress, below which a rate column has no hardening to attribute and
#: is dropped from the strain-share median.  When every column is
#: dropped the strain-share criterion does not gate (the value is still
#: reported, but it is a ratio of two small numbers and swings in
#: sign).  Added 2026-11-06: Al7075-T6 flows almost flat at SHPB rates
#: — hardening cancelled by adiabatic softening — and reads a net rise
#: of -7.5% to +7.7% of median stress across its 100-run campaign and
#: the elastic-cap test runs, with strain shares from -38 to +34
#: (elastic-cap seed 71 failed on -1.33 alone).  Every SS316 run
#: measured rises 54-71%, so the floor sits between the populations
#: and changes no SS316 verdict.
_HARDENING_NEGLIGIBLE_FRAC = 0.20

#: Stress rise (MPa) below which a mesh row/column is treated as flat
#: and dropped from the attribution medians — there is nothing to
#: attribute.  Well under any real material's numerical noise floor.
_RISE_EPS = 1e-6

#: Ceiling on the worst DOWN-step in the rate branch ``f_rate``, as a
#: fraction of the branch's own span.  ``f_eps`` has been gated on
#: monotonicity since the gate existed and ``branch_profiles`` has
#: always computed the same verdict for ``f_rate`` — the gate simply
#: never read it, so a surface whose rate branch folded back could pass
#: provided the coupling term restored sigma's ordering.
#:
#: Quantified rather than boolean, and scaled by the branch's own span,
#: so a legitimately near-flat branch cannot be failed by float noise.
#: Calibrated on the operator's 2026-08-11 review of the 18
#: gate-passing SS316 runs: every accepted run reads exactly 0 and the
#: single rejected one (066) reads 0.0255, so the ceiling has 2.5x
#: margin above and the whole accepted pool sitting on the floor.
_F_RATE_FALL_MAX = 0.01

#: Ceiling on how far ``f_temp`` rises back above its own running
#: minimum across the T* sweep, as a fraction of the branch's span.
#: :data:`_F_TEMP_RATIO_TOL` guards the *endpoints* only, which a
#: parabola walks straight through: a branch that dips and curls back
#: up finishes at or below where it started while carrying a RISING
#: thermal response over the upper half of the envelope.  Monotone
#: softening scores exactly 0.
#:
#: Calibrated on the 2026-08-11 review, which rejected SS316 runs 029,
#: 092 and 148 on exactly this shape.  They read 0.273 / 0.160 / 0.218
#: against endpoint ratios of 0.982 / 0.908 / 0.978 — all three
#: comfortably inside the old criterion — while every accepted run
#: reads 0.  The ceiling sat 3.2x below the mildest rejection.
#:
#: Tightened 0.05 -> 0.0165 on 2026-08-14, after :data:`_GATE_TSTARS`
#: went to 256.  Those 2026-08-11 figures were read on the 16-level
#: sweep, where early inversions scored exactly 0 and "every accepted
#: run reads 0" was partly an artefact of the grid.  Re-measured across
#: all 34 runs the operator has accepted in both models, the accepted
#: maximum is 0.01403 (JC 006) and the mildest rejection is 0.01943
#: (JC 421); this value is the geometric midpoint and separates the two
#: populations completely — 34/34 accepted pass, 6/6 rejections fail
#: (JC 421/484/017, ZA 020/059/102).
#:
#: The window is only 1.38x wide, so the margin is ~15% on each side
#: rather than the 3.2x the original had.  Shared across models: ZA's
#: accepted maximum (0.00755) sits below JC's, so one value serves both
#: and this criterion needs no per-model override.  Revisit as runs
#: accumulate — a single accepted run above 0.0165 would break it.
_F_TEMP_REBOUND_MAX = 0.0165

#: Ceiling on how far delta retraces along the STRAIN axis at fixed
#: rate, as a fraction of ``max|delta|``.  Measured as total variation
#: minus net change, halved — exactly zero for any monotone curve no
#: matter how strongly it bends, which is what makes it independent of
#: :data:`_DELTA_NONLINEARITY_MAX`.  That criterion measures departure
#: from a straight line and so cannot tell a smooth monotone bend from
#: a turning point; this one fires only on the turn, which is the
#: operator's actual complaint ("delta rises then falls, an inverse
#: parabola").
#:
#: Normalised by delta's own peak for the same reason the rate-ordering
#: ceiling is: the question is delta's shape, not its size.
#:
#: Calibrated on the 2026-08-11 review.  Rejections: 046 (0.243), 066
#: (0.137), 029 (0.084), 148 (0.070), 011 (0.062).  The accepted pool
#: reads at or below 0.032 with one exception — run 007 at 0.060, twice
#: the next-worst accepted run — so this criterion also nominated the
#: one member of the ten-run pool the operator had independently
#: decided to retire.  The ceiling sits 1.6x above the accepted pool
#: and 1.2x below the mildest rejection; that lower margin is the
#: tightest in the module and the reason the metric is normalised by
#: delta rather than by stress, which does not separate the two at all.
_DELTA_STRAIN_REVERSAL_MAX = 0.05

#: Clearance, as a fraction of ``max|delta|``, that two per-rate delta
#: curves must each reach past the other before they count as having
#: CROSSED rather than merely touched.  Without it, curves that graze
#: within float noise would register as a defect; the operator draws
#: the same distinction by eye, and run 160 — described as "the bands
#: do not cross, yet reach each other" — scores 0 crossings at this
#: tolerance while runs 029 and 148 score 20 and 21.
_DELTA_CROSS_TOL_FRAC = 0.02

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


#: Inversion depth ceiling for Zerilli-Armstrong, as a fraction of the
#: mesh's median stress.  ``rate_inversions`` COUNTS cells whose stress
#: fails to rise with rate, at a tolerance of ``_MONOTONE_TOL_MPA``
#: (1e-3 MPa — 1e-6 relative, the float32 noise floor), so it fires on
#: drops no operator can see.  On the ZA campaign that made the count
#: uninformative: the operator accepted run 001 carrying 19 inversions
#: whose worst depth is 1.578 MPa, 0.158% of sigma, alongside 004 (1 at
#: 0.078%) and 008 (1 at 0.021%), while every run the operator rejected
#: on visible inversions sits at 0.25% and above.  Depth separates those
#: populations where the count does not, so the ZA profile gates on
#: depth and leaves the count as a reported diagnostic.
#:
#: 0.16% admits run 001 — the deepest inversion the operator has
#: accepted in either model — and rejects the next runs up, which start
#: at 2.5 MPa.  The margin above 001 is thin (1.3%) by construction: the
#: value is set AT the accepted maximum, not between populations, so it
#: should be revisited once more ZA surfaces are reviewed.
#:
#: NOT applied to Johnson-Cook, where every accepted run reads exactly
#: zero inversions and the count criterion is doing real work.
_ZA_INVERSION_DEPTH_FRAC = 0.0016


@dataclass(frozen=True)
class SurfaceProfile:
    """Per-model thresholds and gating decisions for the gate.

    The gate's thresholds were all calibrated on Johnson-Cook runs, and
    two of them do not transfer to Zerilli-Armstrong: applied unchanged
    the gate rejects 116 of 116 ZA runs, including all nine the operator
    accepted on surface review.  A profile carries the differences so
    each model is judged by thresholds calibrated on its own surfaces,
    while the eleven criteria that DO transfer stay shared.

    Mirrors how parameter bounds reach the trainer: the ontology holds a
    named, versioned card, the loader resolves it to plain values, and
    the numerical code consumes those values without importing the
    ontology.

    Attributes
    ----------
    name : str
        Profile identity, recorded on the run so a verdict can be traced
        to the thresholds that produced it.
    version : str
        Bumped whenever any threshold changes.  A stored ``gate_passed``
        is only comparable against others carrying the same version —
        the 2026-08-11 shape criteria and the 2026-08-14 T*-resolution
        change both silently altered what earlier verdicts meant.
        2026-11-06 added the shared ``delta_knee_share`` criterion and
        took the rate mesh from the run's own trained box.  JC
        2026-11-25 stopped judging ``delta_rate_order`` on a negligible
        coupling; ZA stays at 2026-11-12 because it does not gate that
        criterion, so none of its verdicts can move.
    f_temp_rebound_max : float
        Ceiling on the thermal branch's worst rise above its own running
        minimum.  Shared across models.
    delta_rate_order_max : float
        Ceiling on the coupling term's rate-ordering defect.
    gate_delta_rate_order : bool
        Whether ``delta_rate_order`` blocks the verdict.  ``False`` on
        ZA: the accepted ranges are disjoint between models (ZA
        0.0380-0.1402 against JC 0.0000-0.0066) AND no threshold orders
        the operator's ZA verdicts — run 048 was rejected at 0.0621
        while 010 was accepted at 0.1287 — so the criterion is reported
        for ZA but cannot decide.
    max_inversion_depth_frac : float or None
        When set, ``rate_inversions`` is gated on the worst inversion
        DEPTH as a fraction of median stress rather than on the count
        being zero.  ``None`` keeps the count criterion.
    """

    name: str
    version: str
    f_temp_rebound_max: float = _F_TEMP_REBOUND_MAX
    delta_rate_order_max: float = _DELTA_RATE_ORDER_MAX
    gate_delta_rate_order: bool = True
    max_inversion_depth_frac: float | None = None


#: Johnson-Cook: every criterion gated, at the thresholds calibrated on
#: the JC campaigns.
JC_SURFACE_PROFILE = SurfaceProfile(name="JC", version="2026-11-25")

#: Zerilli-Armstrong: ``delta_rate_order`` reported but not gated, and
#: rate inversions judged on depth.  With these two changes the gate
#: passes all nine operator-accepted pinned runs and all seven ensemble
#: members, and no run the operator rejected.
#:
#: Still 2026-11-12 after JC moved to 2026-11-25: that change only stops
#: ``delta_rate_order`` judging a negligible coupling, a criterion ZA
#: reports without gating, so no ZA verdict can differ between the two.
ZA_SURFACE_PROFILE = SurfaceProfile(
    name="ZA",
    version="2026-11-12",
    gate_delta_rate_order=False,
    max_inversion_depth_frac=_ZA_INVERSION_DEPTH_FRAC,
)

#: Model identity (``dyn:ConstitutiveModel`` local name, case-folded) to
#: profile.  Unknown models fall back to the JC profile, which is the
#: stricter of the two.
#:
#: Carries the registry's ``key`` spellings alongside the ontology local
#: names because a profile is per model FAMILY: both Zerilli-Armstrong
#: crystal-structure branches share the ZA surface physics, so
#: ``zerilli_armstrong_fcc`` and ``_bcc`` must not fall through to JC.
_PROFILES = {
    "johnsoncook": JC_SURFACE_PROFILE,
    "jc": JC_SURFACE_PROFILE,
    "zerilliarmstrong": ZA_SURFACE_PROFILE,
    "zerilliarmstrongfcc": ZA_SURFACE_PROFILE,
    "zerilliarmstrongbcc": ZA_SURFACE_PROFILE,
    "za": ZA_SURFACE_PROFILE,
}

#: Attributes probed, in order, when ``model`` is a descriptor rather
#: than a string.  ``family`` first because the profile is per family;
#: ``abbrev`` ("JC" / "ZA") and ``key`` are the registry's other stable
#: identity fields, and ``name`` serves callers passing a plain object
#: that carries its identity there.  NOT ``display_name``: "Zerilli-
#: Armstrong (FCC)" normalises to ``zerilliarmstrong(fcc)`` and matches
#: nothing.
_IDENTITY_ATTRS = ("family", "abbrev", "key", "name")


def _normalize(raw: object) -> str:
    """Case-fold a model identity to a :data:`_PROFILES` lookup key.

    Strips any namespace prefix (so a full ontology URI reduces to its
    local name) and removes the separators that distinguish otherwise
    identical spellings.

    Parameters
    ----------
    raw : object
        Identity string, or anything ``str()`` renders as one.

    Returns
    -------
    str
        Lookup key: local name, case-folded, ``-`` and ``_`` removed.
    """
    return str(raw).rsplit("#", 1)[-1].replace("-", "").replace("_", "").lower()


def profile_for_model(model: object | None) -> SurfaceProfile:
    """Resolve the surface profile for a constitutive model.

    Parameters
    ----------
    model : object or None
        Model identity.  Either a string (``dyn:ConstitutiveModel``
        local name or full URI), or a descriptor carrying its identity
        on one of :data:`_IDENTITY_ATTRS` — which is what
        :class:`~dynamat.models.constitutive.base.ConstitutiveModel`
        does.  ``None`` selects the default.

    Returns
    -------
    SurfaceProfile
        The matching profile, or :data:`JC_SURFACE_PROFILE` when the
        model is unrecognised.  Falling back to the stricter profile
        keeps an unknown model from being waved through on ZA's
        relaxations; the fallback is logged.

    Notes
    -----
    The attribute probe exists because a ``ConstitutiveModel`` has no
    ``name`` field.  Resolving through ``str()`` alone stringified the
    whole dataclass repr and silently returned the JC profile for every
    descriptor — the exact failure the profiles were added to fix, and
    invisible at the call site because the fallback is a valid profile
    rather than an error.
    """
    if model is None:
        return JC_SURFACE_PROFILE

    candidates = [
        value for attr in _IDENTITY_ATTRS
        if (value := getattr(model, attr, None))
    ] or [model]
    for candidate in candidates:
        profile = _PROFILES.get(_normalize(candidate))
        if profile is not None:
            return profile

    logger.debug("no surface profile for model %r; using %s",
                 candidates[0], JC_SURFACE_PROFILE.name)
    return JC_SURFACE_PROFILE


def profile_individual_uri(name: str, version: str) -> str:
    """Prefixed URI of the ontology individual recording a profile.

    The single place the naming rule lives:
    ``dyn:{name}SurfaceProfile_{version with - as _}`` — e.g.
    ``dyn:JCSurfaceProfile_2026_08_14``.  The card writer derives the
    card's ``dyn:usedSurfaceProfile`` link from the
    ``surface_profile`` / ``surface_profile_version`` strings stamped
    on the assessment summary, so re-exporting a run assessed under a
    superseded profile links the OLD individual — profiles are
    immutable and stay resolvable forever, per the bounds-card
    precedent.  A pytest pins this rule to the individuals actually
    present in the platform ontology.

    Parameters
    ----------
    name : str
        Profile name as stamped on the run (``"JC"`` / ``"ZA"``).
    version : str
        Date-stamped profile version (``"2026-08-14"``).

    Returns
    -------
    str
        Prefixed ``dyn:`` URI of the profile individual.
    """
    return f"dyn:{name}SurfaceProfile_{version.replace('-', '_')}"


def profile_from_individual_uri(uri: str) -> tuple[str, str] | None:
    """
    The profile name and version an individual's URI encodes.

    The reverse of :func:`profile_individual_uri`, for a card's
    ``dyn:usedSurfaceProfile`` link: the run-folder loader gives a reopened
    run the profile its card names, so a re-save links the same individual.

    Parameters
    ----------
    uri : str
        Prefixed (``dyn:JCSurfaceProfile_2026_08_14``) or full URI.

    Returns
    -------
    tuple of (str, str) or None
        ``("JC", "2026-08-14")``; ``None`` for a URI that does not follow
        the naming rule.
    """
    local = str(uri).rpartition("#")[2].rpartition(":")[2]
    name, marker, version = local.partition("SurfaceProfile_")
    if not (marker and name and version):
        return None
    return name, version.replace("_", "-")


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
    f_rate_fall: float
    f_temp_ratio: float
    f_temp_rebound: float
    delta_swing_mpa: float
    delta_dominance: float
    delta_nonlinearity: float
    delta_rate_order: float
    delta_strain_reversal: float
    delta_band_crossings: float
    delta_knee_share: float
    backbone_rate_share: float
    backbone_strain_share: float
    forward_bias_share: float
    forward_bias_mpa: float
    solver_rmse_mpa: float
    solver_fast_rmse_ratio: float
    solver_early_rate_trend: float
    solver_late_rate_trend: float
    gate_passed: float


def _branch_fall(values: np.ndarray) -> float:
    """Worst down-step in a branch sweep, over the branch's own span.

    Parameters
    ----------
    values : np.ndarray
        Branch outputs along its sweep, shape ``(n,)``.

    Returns
    -------
    float
        ``max(0, -min(diff))`` divided by ``max - min``.  ``0.0`` for a
        monotone non-decreasing branch and for a perfectly flat one,
        where there is no span to measure a fall against and nothing
        has gone wrong.
    """
    span = float(np.max(values) - np.min(values))
    if span <= 0.0:
        return 0.0
    return float(max(0.0, -float(np.diff(values).min())) / span)


def _branch_rebound(values: np.ndarray) -> float:
    """Worst rise above a branch's own running minimum, over its span.

    The interior companion to an endpoint ratio.  A branch that falls
    and then curls back up finishes at or below where it started — so
    the ratio clears — while carrying a rising response over part of
    the envelope; this reads that rise directly.

    Parameters
    ----------
    values : np.ndarray
        Branch outputs along its sweep, shape ``(n,)``.

    Returns
    -------
    float
        ``max(values - running_min(values)) / (max - min)``.  Exactly
        ``0.0`` for a monotone non-increasing branch, and ``0.0`` for a
        flat one.  A branch that only *rises* scores ``1.0``, but the
        endpoint criterion rejects that case first.
    """
    span = float(np.max(values) - np.min(values))
    if span <= 0.0:
        return 0.0
    return float(np.max(values - np.minimum.accumulate(values)) / span)


def _delta_ordering(
    delta: np.ndarray, sigma_median: float = 0.0,
) -> tuple[float, float]:
    """Coupling-term reversal along strain, and per-rate band crossings.

    Parameters
    ----------
    delta : np.ndarray
        Coupling field on the mesh, shape ``(n_strain, n_rate)``.

    Returns
    -------
    (float, float)
        ``(strain_reversal, band_crossings)``:

        - **strain_reversal** — worst retracing of ``delta`` along the
          strain axis at fixed rate, as a fraction of ``max|delta|``.
          Computed as total variation minus net change, halved, which
          is exactly the amount a curve doubles back; it is ``0`` for
          any monotone curve however strongly it bends, so it measures
          something :func:`_delta_shape`'s straight-line deviation
          structurally cannot — that metric scores a smooth monotone
          bend and a turning point alike.
        - **band_crossings** — how many rate-level *pairs* have their
          signed ``delta`` curves cross along strain, counting only
          pairs where each curve clears the other by more than
          :data:`_DELTA_CROSS_TOL_FRAC` of ``max|delta|``.  Judged on
          signed ``delta`` and over all pairs, where
          :func:`_delta_shape`'s rate ordering is judged on ``|delta|``
          one adjacent step at a time: a pair that separates, crosses
          and re-crosses without any single step falling far shows up
          here and nowhere else.

        A pure-separable network (``delta`` identically zero) returns
        ``(0.0, 0.0)``, and so does a coupling whose peak is below
        :data:`_DELTA_NEGLIGIBLE_FRAC` of ``sigma_median``.  Both
        readings are normalised by delta's own peak, so without that
        floor a numerically flat coupling has its noise judged as shape:
        Al7075-T6 elastic-cap seed 63 (2026-11-06) failed strain
        reversal at 0.347 on a delta of ~2 MPa, 0.3% of its stress.
        Every SS316 run's coupling peaks at 7.9% of stress or more.
    """
    scale = float(np.max(np.abs(delta)))
    if scale <= max(_DELTA_NEGLIGIBLE_FRAC * sigma_median, 0.0):
        return 0.0, 0.0

    diffs = np.diff(delta, axis=0)
    retrace = (
        np.sum(np.abs(diffs), axis=0) - np.abs(np.sum(diffs, axis=0))
    ) / 2.0
    strain_reversal = float(np.max(retrace) / scale)

    tol = _DELTA_CROSS_TOL_FRAC * scale
    crossings = 0
    n_rates = delta.shape[1]
    for a in range(n_rates):
        for b in range(a + 1, n_rates):
            gap = delta[:, b] - delta[:, a]
            if float(gap.min()) < -tol and float(gap.max()) > tol:
                crossings += 1
    return strain_reversal, float(crossings)


def _backbone_shares(
    backbone: np.ndarray, sigma: np.ndarray,
) -> tuple[float, float, bool]:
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

        The third element says whether the strain share is
        *applicable*: rate columns whose net rise along strain is below
        :data:`_HARDENING_NEGLIGIBLE_FRAC` of median stress are dropped,
        and when none remains the surface carries no hardening to
        attribute (a near-perfectly-plastic flow curve) — the share is
        then reported unfiltered and ``False`` tells the gate not to
        judge it.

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
    rise_b = backbone[-1, :] - backbone[0, :]
    rise_s = sigma[-1, :] - sigma[0, :]
    hardening = np.abs(rise_s) > _HARDENING_NEGLIGIBLE_FRAC * abs(
        float(np.median(sigma)))
    if hardening.any():
        return rate_share, _share(rise_b[hardening], rise_s[hardening]), True
    # A flat flow curve: nothing to attribute.  Report the unfiltered
    # ratio as a diagnostic; the caller does not gate on it.
    return rate_share, _share(rise_b, rise_s), False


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
          fraction of ``max|delta|``.  Encodes "a higher rate should
          correct more"; ``|delta|`` rather than signed delta because
          the coupling's sign is a per-run convention, and delta's own
          peak rather than stress because the question is about
          delta's shape, not its size.  ``0`` when ``max|delta|`` is at
          most :data:`_DELTA_NEGLIGIBLE_FRAC` of median stress — a
          negligible coupling's ordering is not judged, exactly as
          :func:`_delta_ordering` skips its reversal and crossings
          (JC profile 2026-11-25; before that the line floored the
          denominator instead, see :data:`_DELTA_NEGLIGIBLE_FRAC`).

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
    # which |delta| FALLS as the rate rises, against delta's own peak so
    # the ratio measures SHAPE.  Zero when the correction grows
    # monotonically with rate, and zero -- not judged -- when the
    # coupling is negligible: the same skip, at the same line, as
    # _delta_ordering's reversal and crossings.
    peak = float(np.max(np.abs(delta)))
    if peak <= _DELTA_NEGLIGIBLE_FRAC * sigma_med:
        return dominance, worst / sigma_med, 0.0
    magnitude_steps = np.diff(np.abs(delta), axis=1)
    worst_fall = float(max(0.0, -float(magnitude_steps.min())))
    return dominance, worst / sigma_med, worst_fall / peak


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


#: Rate floor :func:`_compute_norm_buffers` clamps a network's box to.
#: A checkpoint whose stored floor sits here predates the 2026-08-06
#: box fix (``0edd3c70``): its edge came from the ramp-through tail,
#: not from any operator decision, so the gate does not sweep it.
_LEGACY_RATE_BOX_FLOOR = 1.0


def _gate_rate_box(network, windowed) -> tuple[float, float]:
    """Rate span the gate judges: the run's own trained box.

    The box a network was trained over is stored in its checkpoint
    (``get_normalization``) and is what the probe swept when the latch
    fired.  By default it equals the sustained-rate envelope, but the
    operator may widen it (Training Config -> Input Domain) to anchor
    the branches below the slowest sustained rate with off-trajectory
    physics.  A widened run is certified over everything it was trained
    over: on the Al7075-T6 campaign (2026-11-05) 99/100 rate branches
    dipped and rebounded between 98 and ~600 /s, invisible to a gate
    that started at the 601 /s sustained floor.

    Falls back to the dataset's sustained-rate envelope when the network
    exposes no box (test stubs) or its floor is the legacy 1 /s clamp.
    """
    sustained = _sustained_rate_box(windowed)
    get_box = getattr(network, "get_normalization", None)
    if get_box is None:
        return sustained
    _, (lo, hi), _ = get_box()
    lo, hi = float(lo), float(hi)
    if lo <= _LEGACY_RATE_BOX_FLOOR or not np.isfinite(lo) or hi <= lo:
        return sustained
    return lo, hi


def _delta_knee_share(
    network,
    eps_all: np.ndarray,
    ts_all: np.ndarray,
    rates: np.ndarray,
    sigma_median: float,
) -> float:
    """Share of delta's strain-axis travel spent below the knee strain.

    For each gate rate, sweep delta along strain from the window's start
    to its end (T* read off the pooled trajectory, as everywhere else in
    the gate) and take its total variation below
    :data:`_DELTA_KNEE_STRAIN` over its total variation.  Total
    variation rather than net rise: bounded in [0, 1], and a delta that
    spikes in the knee and returns does not read as small because its
    net change is.

    The verdict is the median over rate columns, as for the backbone
    shares.  Columns whose total travel is below
    ``_DELTA_NEGLIGIBLE_FRAC`` of median stress are dropped — a
    numerically flat coupling has no shape to judge — and when every
    column is dropped, or the window starts above the knee, the share is
    0.0.  A pure separable network therefore scores 0.

    Returns
    -------
    float
        0.0 (delta's travel all in the plastic range) to 1.0 (all of it
        inside the knee).
    """
    lo, hi = float(eps_all.min()), float(eps_all.max())
    if lo >= _DELTA_KNEE_STRAIN or hi <= lo:
        return 0.0
    order = np.argsort(eps_all)
    strains = np.union1d(
        np.linspace(lo, hi, _GATE_KNEE_STRAINS),
        [min(_DELTA_KNEE_STRAIN, hi)],
    )
    tstars = np.interp(strains, eps_all[order], ts_all[order])
    delta = np.asarray(
        evaluate_components(
            network, strains[:, None], rates[None, :], tstars[:, None],
        )["delta"],
        dtype=np.float64,
    ).reshape(strains.size, rates.size)
    steps = np.abs(np.diff(delta, axis=0))
    in_knee = strains[1:] <= _DELTA_KNEE_STRAIN
    total = steps.sum(axis=0)
    knee = steps[in_knee].sum(axis=0)
    usable = total > _DELTA_NEGLIGIBLE_FRAC * max(sigma_median, 0.0)
    if not usable.any():
        return 0.0
    return float(np.median(knee[usable] / total[usable]))


def _forward_bias(
    parameter_layer,
    tests,
    strain_floor: float,
    device: torch.device,
) -> tuple[float, float]:
    """How systematically the analytic head misses the data.

    Per test, the median of ``sigma_head - sigma_obs`` over its
    in-window points at or above ``strain_floor``, with the head
    evaluated on the measured (strain, rate, T*) trajectory, as
    :class:`.model_assessor.ModelAssessor` evaluates it.  The median
    rather than the mean keeps a trace's ragged end from deciding.  No
    elastic cap: from the 0.02 floor E*eps exceeds every flow stress
    (1434 MPa on Al7075-T6), so the cap would not bind anyway.

    Returns
    -------
    tuple[float, float]
        ``(share, median_mpa)``.  ``share`` is the fraction of tests
        whose offset exceeds :data:`_FORWARD_BIAS_FRAC` of the median
        observed stress.  ``median_mpa`` is the signed median offset
        over tests, negative when the head under-predicts.  Both are
        0.0 when no test has a point on the span.
    """
    offsets, observed = [], []
    for test in tests:
        strain = np.asarray(test.strain, dtype=np.float64)
        mask = (np.asarray(test.w_point) > 0) & (strain >= strain_floor)
        if not mask.any():
            continue

        def _t(values) -> torch.Tensor:
            return torch.tensor(
                np.asarray(values, dtype=np.float64)[mask],
                dtype=torch.float32, device=device,
            )

        with torch.no_grad():
            head = parameter_layer(
                _t(test.strain), _t(test.strain_rate), _t(test.T_star),
            )
        head = head.detach().cpu().numpy().astype(np.float64).reshape(-1)
        obs = np.asarray(test.stress, dtype=np.float64)[mask]
        offsets.append(float(np.median(head - obs)))
        observed.append(obs)
    if not offsets:
        return 0.0, 0.0
    offsets_arr = np.asarray(offsets)
    tolerance = _FORWARD_BIAS_FRAC * float(np.median(np.concatenate(observed)))
    share = float(np.mean(np.abs(offsets_arr) > tolerance))
    return share, float(np.median(offsets_arr))


#: Dataset attributes the forward solver's material model needs (see
#: :func:`~dynamat.models.calibration.pinn.forward.checkpoint.material_from_dataset`).
_SOLVER_MATERIAL_ATTRS = ("density", "specific_heat", "melting_point", "T_room")


def _rate_trend(log_rate: np.ndarray, bias: np.ndarray) -> float:
    """Least-squares change in ``bias`` across the span of ``log_rate``.

    The slope of ``bias`` on ``ln(rate)`` times the ln-rate span of the
    tests it is fitted on: how much further below (negative) or above
    the data the solver sits at the fastest test than at the slowest,
    read off the line through all of them.  NaN entries are skipped.
    NaN when fewer than two distinct rates remain.
    """
    ok = np.isfinite(bias)
    x, y = log_rate[ok], bias[ok]
    if x.size < 2:
        return float("nan")
    span = float(np.ptp(x))
    if span <= 0.0:
        return float("nan")
    dx = x - x.mean()
    return float(np.dot(dx, y - y.mean()) / np.dot(dx, dx) * span)


def _solver_rate_fidelity(
    network,
    dataset: "CalibrationDataset",
    tests,
    strain_floor: float,
    strain_ceiling: float,
    device: str,
) -> tuple[float, float, float, float]:
    """How the forward solver's curves miss the data, by rate.

    Report-only (see :data:`_SOLVER_EARLY_BAND_FRAC` for the why).  Each
    test is solved at its own mean rate over its loading window (the
    Forward Predictions page's per-test rate), from rest at ``T_room``,
    with the solver's own adiabatic heating and elastic cap.  The
    solution is interpolated onto the test's in-window strains at or
    above ``strain_floor`` and compared against the measured stress.
    Solving at each test's rate rather than reading the page's 500 /s
    lattice keeps a lattice interpolation error out of the reading.

    Parameters
    ----------
    network : SeparableNetwork
        The surface being certified.
    dataset : CalibrationDataset
        Supplies the thermal properties (:data:`_SOLVER_MATERIAL_ATTRS`).
    tests : list
        Windowed tests carrying ``stress``.
    strain_floor, strain_ceiling : float
        The gate mesh's strain span; the early band is its first
        :data:`_SOLVER_EARLY_BAND_FRAC`.
    device : str
        Torch device the network lives on.

    Returns
    -------
    tuple[float, float, float, float]
        ``(rmse_mpa, fast_rmse_ratio, early_trend, late_trend)``:

        - ``rmse_mpa``: median over tests of the per-test RMSE.
        - ``fast_rmse_ratio``: median RMSE of the tests at or above the
          :data:`_SOLVER_FAST_QUANTILE` rate quantile over that of the
          rest.  Above 1 when the fast tests are predicted worse.
        - ``early_trend`` / ``late_trend``: per test, the mean signed
          miss ``sigma_solver - sigma_obs`` in the band, over the median
          observed stress; then its fitted change across the tests'
          rate span (:func:`_rate_trend`).  Negative when the solver
          falls further short the faster the test.  Tests with no point
          in a band are left out of that band's fit.

        All four are NaN when the dataset carries no thermal properties
        (test stubs), fewer than two tests have points on the span, or
        the solve fails.  A failed solve is logged, never raised: a
        report-only reading must not cost the run its gate verdict.
    """
    nan = (float("nan"),) * 4
    if any(getattr(dataset, attr, None) is None for attr in _SOLVER_MATERIAL_ATTRS):
        return nan

    rates, strains, observed = [], [], []
    for test in tests:
        window = np.asarray(test.w_point) > 0
        strain = np.asarray(test.strain, dtype=np.float64)
        mask = window & (strain >= strain_floor)
        if not mask.any():
            continue
        rate = float(np.mean(np.abs(np.asarray(test.strain_rate, dtype=np.float64)[window])))
        if not (np.isfinite(rate) and rate > 0.0):
            continue
        rates.append(rate)
        strains.append(strain[mask])
        observed.append(np.asarray(test.stress, dtype=np.float64)[mask])
    if len(rates) < 2:
        return nan

    try:
        from ..forward.checkpoint import material_from_dataset
        from ..forward.solver import constitutive_predict_multi

        predictions = constitutive_predict_multi(
            network=network,
            strain_rate_profiles=rates,
            material=material_from_dataset(dataset),
            t_spans=[
                (0.0, float(eps.max()) * (1.0 + _SOLVER_STRAIN_MARGIN) / rate)
                for eps, rate in zip(strains, rates)
            ],
            T0=float(dataset.T_room),
            n_eval=_SOLVER_N_EVAL,
            device=device,
        )
    except Exception:  # noqa: BLE001 — report-only; see Returns
        logger.warning(
            "Forward solve for the solver_* gate diagnostics failed; "
            "reported as NaN.", exc_info=True,
        )
        return nan
    if len(predictions) != len(rates):
        return nan

    sigma_median = float(np.median(np.concatenate(observed)))
    if not sigma_median > 0.0:
        return nan
    split = strain_floor + _SOLVER_EARLY_BAND_FRAC * (strain_ceiling - strain_floor)
    rmse, early, late = [], [], []
    for pred, eps, obs in zip(predictions, strains, observed):
        miss = np.interp(
            eps,
            np.asarray(pred.strain, dtype=np.float64),
            np.asarray(pred.stress, dtype=np.float64),
        ) - obs
        rmse.append(float(np.sqrt(np.mean(miss ** 2))))
        in_early = eps <= split
        early.append(float(miss[in_early].mean()) / sigma_median
                     if in_early.any() else float("nan"))
        late.append(float(miss[~in_early].mean()) / sigma_median
                    if (~in_early).any() else float("nan"))

    rate_arr, rmse_arr = np.asarray(rates), np.asarray(rmse)
    fast = rate_arr >= np.quantile(rate_arr, _SOLVER_FAST_QUANTILE)
    ratio = float("nan")
    if fast.any() and (~fast).any():
        rest = float(np.median(rmse_arr[~fast]))
        if rest > 0.0:
            ratio = float(np.median(rmse_arr[fast])) / rest
    log_rate = np.log(rate_arr)
    return (
        float(np.median(rmse_arr)),
        ratio,
        _rate_trend(log_rate, np.asarray(early)),
        _rate_trend(log_rate, np.asarray(late)),
    )


def evaluate_surface_gate(
    network: "SeparableNetwork",
    dataset: "CalibrationDataset",
    device: str = "cpu",
    profile: SurfaceProfile | None = None,
    parameter_layer=None,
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
    profile : SurfaceProfile, optional
        Per-model thresholds.  Defaults to :data:`JC_SURFACE_PROFILE`,
        which is the historical behaviour and the stricter of the two —
        pass :data:`ZA_SURFACE_PROFILE` (or use :func:`profile_for_model`)
        for Zerilli-Armstrong, whose surfaces the JC thresholds reject
        wholesale.  Every measured value is independent of the profile;
        only ``gate_passed`` depends on it.
    parameter_layer : callable, optional
        The run's analytic head, ``(eps, rate, T*) -> sigma`` on
        tensors, as :class:`.model_assessor.ModelAssessor` holds it.
        It drives the forward-bias criterion, the one criterion that
        reads the card rather than the NN surface, and it needs each
        test's observed ``stress``.  When omitted, both forward-bias
        values are NaN and the criterion does not gate.  Every
        assessment passes it; only shape-only callers (tests, notebook
        stubs) leave it out.

    Returns
    -------
    SurfaceGateResult
        Quantified criteria plus ``gate_passed`` (1.0 / 0.0).

    Raises
    ------
    ValueError
        When no test contributes windowed data (degenerate dataset).
    """
    profile = profile or JC_SURFACE_PROFILE
    network.eval()
    eps_all, _, ts_all = _pooled_window(dataset)

    order = np.argsort(eps_all)
    strains = np.linspace(
        max(float(eps_all.min()), _CLEAN_PROBE_STRAIN_FLOOR),
        float(eps_all.max()), _GATE_STRAINS,
    )
    tstars = np.interp(strains, eps_all[order], ts_all[order])
    # Rates span the run's own trained rate box (``_input_box``, stored
    # in the checkpoint) — by default the sustained-rate envelope, lower
    # when the operator widened it — not the pooled in-window minimum.
    # See _gate_rate_box.  Every test
    # ramps up through low rate inside its loading window, so the pooled
    # minimum sits below any condition a test sustained and below every
    # point a loss term supervises (98/s against 602/s on the Al7075-T6
    # campaign at min strain 0.002).  Sweeping there scored 48 rate
    # inversions on networks monotone across the whole supervised band,
    # and fed the same unsupervised tail to the branch sweep below.
    # Tests with an empty window are skipped, as _pooled_window does —
    # their median would be NaN.
    windowed = [t for t in dataset.tests if np.any(np.asarray(t.w_point) > 0)]
    rate_lo, rate_hi = _gate_rate_box(network, windowed)
    rates = np.geomspace(
        max(rate_lo, 1.0), max(rate_hi, rate_lo * (1.0 + 1e-6)), _GATE_RATES,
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
    f_rate_fall = _branch_fall(profiles["rate"]["values"])
    temp_values = profiles["temp"]["values"]
    first = float(temp_values[0])
    f_temp_ratio = float(temp_values[-1]) / first if first > 0.0 else float("inf")
    f_temp_rebound = _branch_rebound(temp_values)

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
    rate_share, strain_share, strain_share_applies = _backbone_shares(
        backbone_grid, sigma_grid,
    )
    strain_reversal, band_crossings = _delta_ordering(
        delta_grid, float(np.median(sigma_grid)),
    )
    knee_share = _delta_knee_share(
        network, eps_all, ts_all, rates, float(np.median(sigma_grid)),
    )
    if parameter_layer is None:
        forward_share = forward_mpa = float("nan")
        forward_ok = True
    else:
        forward_share, forward_mpa = _forward_bias(
            parameter_layer, windowed, float(strains[0]), dev,
        )
        forward_ok = forward_share <= _FORWARD_BIAS_SHARE_MAX
    # Report-only: never enters ``passed`` below.
    solver_rmse, solver_ratio, solver_early, solver_late = _solver_rate_fidelity(
        network, dataset, windowed, float(strains[0]), float(strains[-1]),
        device,
    )

    # Rate monotonicity: count, or depth against median stress when the
    # profile says so.  ZA accepts shallow inversions the count cannot
    # distinguish from visible ones (see _ZA_INVERSION_DEPTH_FRAC).
    if profile.max_inversion_depth_frac is None:
        monotone_ok = inversions == 0
    else:
        sigma_median = float(np.median(sigma_grid))
        monotone_ok = (
            max_depth <= profile.max_inversion_depth_frac * sigma_median
            if sigma_median > 0.0 else inversions == 0
        )

    passed = (
        monotone_ok
        and spread_frac >= _CLEAN_MIN_SPREAD
        and f_eps_monotone
        and f_rate_fall <= _F_RATE_FALL_MAX
        and f_temp_ratio <= 1.0 + _F_TEMP_RATIO_TOL
        and f_temp_rebound <= profile.f_temp_rebound_max
        and dominance <= _DELTA_DOMINANCE_MAX
        and nonlinearity <= _DELTA_NONLINEARITY_MAX
        and (rate_order <= profile.delta_rate_order_max
             or not profile.gate_delta_rate_order)
        and strain_reversal <= _DELTA_STRAIN_REVERSAL_MAX
        and band_crossings == 0
        and knee_share <= _DELTA_KNEE_SHARE_MAX
        and rate_share >= _BACKBONE_SHARE_MIN
        and (strain_share >= _BACKBONE_SHARE_MIN
             or not strain_share_applies)
        and forward_ok
    )
    return {
        "rate_inversions": float(inversions),
        "max_inversion_depth_mpa": float(max_depth),
        "rate_spread_frac": float(spread_frac),
        "f_eps_monotone": 1.0 if f_eps_monotone else 0.0,
        "f_rate_fall": float(f_rate_fall),
        "f_temp_ratio": float(f_temp_ratio),
        "f_temp_rebound": float(f_temp_rebound),
        "delta_swing_mpa": float(swings["max_swing_mpa"]),
        "delta_dominance": float(dominance),
        "delta_nonlinearity": float(nonlinearity),
        "delta_rate_order": float(rate_order),
        "delta_strain_reversal": float(strain_reversal),
        "delta_band_crossings": float(band_crossings),
        "delta_knee_share": float(knee_share),
        "backbone_rate_share": float(rate_share),
        "backbone_strain_share": float(strain_share),
        "forward_bias_share": float(forward_share),
        "forward_bias_mpa": float(forward_mpa),
        "solver_rmse_mpa": float(solver_rmse),
        "solver_fast_rmse_ratio": float(solver_ratio),
        "solver_early_rate_trend": float(solver_early),
        "solver_late_rate_trend": float(solver_late),
        "gate_passed": 1.0 if passed else 0.0,
    }
