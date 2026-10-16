"""Pulse alignment for SHPB signals.

Role
----
Aligns transmitted and reflected pulses to the incident pulse by
finding integer sample shifts that maximise a weighted fitness.  The
3-pulse aligner (:meth:`PulseAligner.align`) optimises two shifts
(transmitted + reflected).  Since 2026-10-15 the fitness is decided by
the operator's criterion as *timing*: ``'toe'`` (the transmitted pulse
alone, its toe laid on the incident's, absolute strain) and ``'timing'``
(the crossing times of transmitted + reflected against the incident at
10-75 % of its peak); the four equilibrium metrics -- Force Balance
Coefficient (FBC), Concordance Correlation Coefficient (CCC), Strain
Rate Coefficient of Variation (SRCV), Normalised RMSE between the
1-wave and 3-wave force traces -- stay as small-weight tie-breaks
(:data:`DEFAULT_WEIGHTS`).  The elastic 2-pulse variant
(:meth:`PulseAligner.align_elastic`) optimises a single shift
(transmitted) with the same two timing terms and an NCC +
amplitude-normalised NRMSE blend -- used during bar-on-bar
calibration where the specimen and reflected pulse are absent.

Optimisation runs via SciPy's :func:`differential_evolution` over
caller-bounded integer shift ranges; the equilibrium metrics are
evaluated only over the *linear region* of the incident pulse (its
loading ramp: the slice of the leading edge between the steepest
slope's k-linear-fraction crossings, see
:meth:`PulseAligner.scoring_region`).  The search is seeded
(``seed``), so a stored seed repeats it exactly;
:meth:`PulseAligner.align_ensemble` runs the two-pass seeded ensemble
(a wide pass, a confirming narrow pass) whose choice is one such seeded
search, replayed from its box and seed (:class:`EnsembleAlignment`).

Pure signal-processing — no RDF / ontology coupling, no Qt, no I/O.
Stateless beyond the configured wave speed, specimen height,
``k_linear`` fraction, fitness weights and gauge factors.

Ontology Terms
--------------
None read or written here.  Alignment parameters are stored on the
``dyn:AlignmentParams`` instance by the callers (``dyn:hasKLinear``,
``dyn:hasFBCWeight``, ``dyn:hasCCCWeight``, ``dyn:hasSRCVWeight``,
``dyn:hasNRMSEWeight``, ``dyn:hasRampMatchWeight``,
``dyn:hasInitialLinearityWeight``, ``dyn:hasToeWeight``,
``dyn:hasTimingWeight``, the requested box ``dyn:hasTransmittedShift`` /
``dyn:hasReflectedShift``); the search's passes, seeds and fitness on the
``dyn:ShiftSearchActivity`` (:mod:`dynamat.mechanical.shpb.io.shift_search`,
from :class:`EnsembleAlignment`, :data:`DE_POPSIZE`,
:data:`MEMBER_AGREEMENT_SAMPLES`, :data:`ENSEMBLE_PASS1_RUNS`,
:meth:`PulseAligner.fitness`).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` — supplies the
  segmented input pulses.
- :mod:`dynamat.mechanical.shpb.core.tukey_window` — optional taper
  for the segments; standalone since the wizard's Tukey page was
  retired, and no longer part of the alignment path.
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — final
  consumer of aligned pulses; the equilibrium metrics this aligner
  optimises are mirrored in ``StressStrainCalculator``'s output.
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.alignment_page` —
  wizard page that drives :class:`PulseAligner`.

References
----------
Gray, G. T. (2000). Classic Split-Hopkinson Pressure Bar Testing.
ASM Handbook, Vol. 8: Mechanical Testing and Evaluation.

Chen, W. W., & Song, B. (2011). Split Hopkinson (Kolsky) Bar: Design,
Testing and Applications. Springer.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import differential_evolution

logger = logging.getLogger(__name__)


# Differential-evolution config shared by the 3-pulse and elastic
# 2-pulse aligners.  Centralised here so future tuning changes one
# place — both align() and align_elastic() forward to these values.
# The shifts are integers (integrality on every axis) and there is no
# gradient polish: L-BFGS-B on an objective constant between integers
# never moved.  Population 15 per axis (SciPy's default): on the 95
# operator-revised analyses (2026-10-15, wide box +/- N/2, seeds 1-5) it
# gives the same shifts as 50 at a third of the evaluations (median 1590,
# 0.63 s serial), seeds agreeing within 13 samples; 10 lost the basin once
# (one seed 7195 samples off).
_DE_STRATEGY: str = "best2bin"
#: Public: the run dashboard (``mechanical.shpb.report``) prints it with the method settings.
DE_POPSIZE: int = 15
_DE_MAXITER: int = 250
_DE_TOL: float = 5e-5

# --- The operator's criterion as timing: the 'toe' and 'timing' terms ---
# A gap of g samples scores 1 / (1 + (g / scale)^2): 1 on the target, 0.5
# one scale away.  'toe' (T alone): T's shift against decision_rules.t_estimate
# (T's toe on the incident's, absolute strain).  'timing' (T + R): the RMS of
# the crossing-time gaps of T + R against the incident at 10/25/50/75 % of its
# peak (decision_rules.EquilibriumTiming).  Scales: the operator's own scatter
# on repeat analyses within a session (rules v2 study, 2026-10-14, 95 records,
# session medians) T 176 and R 83 samples at 12.5 ns, so a gap inside the
# operator's scatter keeps over half the term.  Halving or doubling both
# changed the wide-box result by at most 4 % of records (2026-10-15).  Another
# sampling rate needs re-validation.
TOE_SCALE_SAMPLES: float = 176.0
TIMING_SCALE_SAMPLES: float = 83.0

#: Weight keys of the specimen fitness (:meth:`PulseAligner.align`).
WEIGHT_KEYS: tuple[str, ...] = ('fbc', 'ccc', 'srcv', 'nrmse', 'ramp', 'linearity', 'toe', 'timing')

#: The fitness before 2026-10-15: four equilibrium terms, nothing else.  What
#: an analysed record without ``dyn:hasToeWeight`` / ``dyn:hasTimingWeight``
#: replays with (absent terms are 0).
LEGACY_WEIGHTS: dict[str, float] = {'fbc': 0.35, 'ccc': 0.25, 'srcv': 0.25, 'nrmse': 0.15}

#: The default fitness (the ``gui:hasDefaultValue`` of the eight
#: ``dyn:AlignmentParams`` weights).  Toe 0.63 and timing 0.27 decide; the
#: four equilibrium terms keep 0.10 in their old proportions as tie-breaks;
#: ramp and linearity stay off (linearity would tie the shifts to the t = 0
#: threshold).  Chosen 2026-10-15 on the even-numbered half of the 95
#: operator-revised analyses (one seeded run on the wide box, joint
#: |dT|, |dR| <= 200 samples): toe:timing 30:70 60 %, 50:50 69 %, 70:30
#: 71 %, 85:15 73 % (one record more, p90 |dR| 182 vs 174: 70:30 kept);
#: tie-break total 0 / 0.05 / 0.10 / 0.20 / 0.35 all 69-71 %.  Held-out odd
#: half 81 %, all 95 76 % (the old four-term fitness 2 %; the v2 rules 77 %).
DEFAULT_WEIGHTS: dict[str, float] = {
    'fbc': 0.035, 'ccc': 0.025, 'srcv': 0.025, 'nrmse': 0.015,
    'ramp': 0.0, 'linearity': 0.0, 'toe': 0.63, 'timing': 0.27,
}

# --- Two-pass seeded ensemble (PulseAligner.align_ensemble) ---
# Seeded runs per pass.  Pass 1 searches the given box, pass 2 a narrow box
# around pass 1's median.
ENSEMBLE_PASS1_RUNS: int = 5
ENSEMBLE_PASS2_RUNS: int = 5
# Pass-2 half-width per axis: clip(factor * pass-1 std, min, max) samples.
_PASS2_SPREAD_FACTOR: float = 3.0
_PASS2_HALF_MIN: int = 100
_PASS2_HALF_MAX: int = 1000
# A pass median this close to a bound (samples) sits on it.
_BOUND_EDGE: int = 10
# A pass-1 median on a bound widens the box once by this factor (about its centre).
_WIDEN_FACTOR: float = 2.0
# Members within this many samples of the chosen pair (each searched axis) agree
# with it (SearchPass.agreement; the run dashboard flags a pass 2 with fewer than 4
# of 5 agreeing).  Popsize 15 on the 95 operator-revised analyses: seeds agree
# within 13 samples when they share a basin.
MEMBER_AGREEMENT_SAMPLES: int = 20
#: The first seed of a search no caller seeds (pass 1's first run; the record
#: stores it as the pass's ``dyn:hasFirstSeed``).
DEFAULT_SEARCH_SEED: int = 1


@dataclass(frozen=True)
class SearchPass:
    """
    One pass of the seeded ensemble: its box and each member's shift pair.

    Attributes
    ----------
    bounds_t, bounds_r : tuple of (int, int)
        The box searched (``bounds_r`` is ``(0, 0)`` on an elastic test).
    seeds : tuple of int
        One seed per member.
    shifts : tuple of (int, int)
        Each member's shift pair, in seed order.
    """

    bounds_t: tuple[int, int]
    bounds_r: tuple[int, int]
    seeds: tuple[int, ...]
    shifts: tuple[tuple[int, int], ...]

    @property
    def median(self) -> tuple[float, float]:
        """Per-axis median of the members' shifts."""
        values = np.asarray(self.shifts, dtype=float)
        return float(np.median(values[:, 0])), float(np.median(values[:, 1]))

    @property
    def spread(self) -> tuple[float, float]:
        """Per-axis standard deviation of the members' shifts (samples)."""
        values = np.asarray(self.shifts, dtype=float)
        return float(np.std(values[:, 0])), float(np.std(values[:, 1]))

    def on_bound(self, edge: int = _BOUND_EDGE) -> tuple[bool, bool]:
        """Whether the median sits within *edge* of a bound, per searched (not pinned) axis."""
        out = []
        for value, (lo, hi) in zip(self.median, (self.bounds_t, self.bounds_r)):
            out.append(bool(lo != hi and min(value - lo, hi - value) <= edge))
        return out[0], out[1]

    def agreement(self, pair: tuple[int, int], tolerance: int = MEMBER_AGREEMENT_SAMPLES) -> int:
        """
        How many members lie within *tolerance* samples of *pair* on every searched axis.

        Parameters
        ----------
        pair : tuple of (int, int)
            The chosen ``(shift_t, shift_r)``.
        tolerance : int, optional
            Samples; :data:`MEMBER_AGREEMENT_SAMPLES` by default.

        Returns
        -------
        int
            Agreeing members, out of ``len(self.shifts)``.  A pinned axis
            (``lo == hi``, the reflected axis of an elastic test) is not
            judged.
        """
        searched = [lo != hi for lo, hi in (self.bounds_t, self.bounds_r)]
        return sum(1 for member in self.shifts
                   if all(not on or abs(m - c) <= tolerance for m, c, on in zip(member, pair, searched)))

    def closest_to_median(self) -> int:
        """Index of the member nearest the median (the lowest seed on a tie)."""
        values = np.asarray(self.shifts, dtype=float)
        return int(np.argmin(np.hypot(*(values - np.asarray(self.median)).T)))

    def to_dict(self) -> dict:
        """JSON-ready form."""
        return {"bounds_t": list(self.bounds_t), "bounds_r": list(self.bounds_r),
                "seeds": list(self.seeds), "shifts": [list(s) for s in self.shifts],
                "median": list(self.median), "spread": list(self.spread),
                "on_bound": list(self.on_bound())}


@dataclass(frozen=True)
class EnsembleAlignment:
    """
    The two-pass seeded ensemble's choice and what replays it.

    Attributes
    ----------
    shift_t, shift_r : int
        The chosen member's shift pair (``shift_r`` 0 on an elastic test).
    seed : int
        Its seed.
    bounds_t, bounds_r : tuple of (int, int)
        Its pass's box: one seeded search with *seed* on this box returns
        the pair exactly (what the record stores).
    passes : tuple of SearchPass
        Pass 1 (and, after a widening, the widened pass 1) then pass 2.
    widened : bool
        Pass 1's median sat on a bound and the box was widened once.
    asks : tuple
        :class:`~dynamat.mechanical.shpb.core.decision_rules.Ask` items:
        ``"bounds"`` when pass 1 still sits on a bound (no pass 2 ran).
    """

    shift_t: int
    shift_r: int
    seed: int
    bounds_t: tuple[int, int]
    bounds_r: tuple[int, int]
    passes: tuple[SearchPass, ...]
    widened: bool = False
    asks: tuple = ()

    @property
    def shifts(self) -> tuple[int, int]:
        """``(shift_t, shift_r)``."""
        return self.shift_t, self.shift_r

    @property
    def spreads(self) -> tuple[tuple[float, float], ...]:
        """Per-pass ``(std T, std R)``: the shift uncertainty the seeds show."""
        return tuple(p.spread for p in self.passes)

    def to_dict(self) -> dict:
        """JSON-ready form."""
        return {"shifts": [self.shift_t, self.shift_r], "seed": self.seed,
                "bounds_t": list(self.bounds_t), "bounds_r": list(self.bounds_r),
                "widened": self.widened, "passes": [p.to_dict() for p in self.passes],
                "asks": [a.to_dict() for a in self.asks]}

# The scoring (linear) region lies on the incident's leading edge, the part
# of the rise between these fractions of peak |incident|.  Below the low one
# sits the segmentation's amplitude-mask step (samples under
# hasSegmentThreshold * peak are zeroed, 0.01 by default): a one-sample jump
# whose raw gradient beat the real ramp on 121 of the 145 aligned tests of
# the 2026-10-13 corpus and left a 3-sample scoring region.
_RAMP_LOW_FRAC: float = 0.10
_RAMP_HIGH_FRAC: float = 0.90

# Moving-average width for the ramp slope, as a fraction of the 10-90 % edge
# length (the edge spans 916-4937 samples on that corpus, so ~45-250 samples).
# Raw sample-to-sample gradients are noise-dominated on the ramp; unsmoothed,
# the walk-out to the k-linear crossing stopped within a few samples on 7 of
# the 145 tests.  Relative, so it scales with the sampling rate.
_RAMP_SMOOTH_FRAC: float = 0.05

# --- The operator's criterion as score terms (both weighted 0 by default) ---
# Ramp match ('ramp'): the incident's 10-90 % leading edge, widened on each
# side by this fraction of its own length, is where the rising portions of
# the incident and of (transmitted - reflected) are compared, so a T-R ramp
# that starts somewhat early or late still overlaps it.
_RAMP_MATCH_PAD_FRAC: float = 0.5
# Initial linearity ('linearity'): the stress-strain portion scored for
# straightness runs from t = 0 to where the 1-wave stress first reaches this
# fraction of its peak (the loading part the operator straightens by hand).
_LINEARITY_STRESS_FRAC: float = 0.5
# Fewer samples than this in that portion: the term is 0 (no curve to judge).
_LINEARITY_MIN_SAMPLES: int = 10

# --- Front-threshold proposal (propose_front_threshold) ---
# Median incident rise time (10-85 %) with the 381 um copper shaper on the
# 2026-10-13 corpus, the configuration the default threshold suits.  Rise
# times there: 16.2 us (381 um), 18.8 us (508 um), 28.4 us (635 um) median.
_REFERENCE_RISE_TIME_S: float = 16.2e-6
# Upper limit of a proposal: past it t = 0 would sit well up the ramp.
_MAX_PROPOSED_FRONT_THRESHOLD: float = 0.2

# --- Geometric search region (geometric_search_bounds) ---
# Half-widths of the shift search around the geometric expectation, as
# times: the 95th percentile of |stored shift - geometric shift| over the
# 2026-10-13 corpus, among tests whose geometry is consistent (T: 58 tests,
# gauge pairs without StrainGauge_SHPB_002, whose catalog distance is off
# by ~300 mm; R: 137 tests, without SS316A356-0045..0050, whose reflected
# pulse arrives ~3900 samples late).  2153 and 2773 samples at 12.5 ns,
# rounded up to 2200 / 2800.  The operators' shifts sit systematically
# before the geometry (T median -1330 samples): the ramps they match take
# time to build through the specimen.
GEOMETRIC_HALF_WIDTH_T_S: float = 2200 * 12.5e-9
GEOMETRIC_HALF_WIDTH_R_S: float = 2800 * 12.5e-9

# Fraction of peak |incident| at which `compute_aligned_time` places t=0.
# Public because it is the single source of truth shared with the ontology
# default on `dyn:hasFrontThreshold` and with the fallback in
# `dynamat.gui.widgets.analysis.shpb.pages.alignment_page`, which reads the
# user-supplied value from the form and lands here when the field is absent.
DEFAULT_FRONT_THRESHOLD: float = 0.08


def _widen(bounds: tuple[int, int], limit: tuple[int, int]) -> tuple[int, int]:
    """*bounds* widened by :data:`_WIDEN_FACTOR` about its centre, inside *limit*."""
    lo, hi = bounds
    if lo == hi:
        return bounds
    centre, half = (lo + hi) / 2.0, (hi - lo) / 2.0 * _WIDEN_FACTOR
    return max(limit[0], int(np.floor(centre - half))), min(limit[1], int(np.ceil(centre + half)))


def _similarity(gap: float, scale: float) -> float:
    """``1 / (1 + (gap / scale)^2)``: 1 at no gap, 0.5 one scale away, 0 for an infinite gap."""
    if not np.isfinite(gap):
        return 0.0
    return float(1.0 / (1.0 + (gap / scale) ** 2))


def geometric_shifts(
    raw_start: dict[str, int],
    *,
    incident_gauge_distance: float,
    transmitted_gauge_distance: float,
    incident_wave_speed: float,
    transmitted_wave_speed: float,
    sampling_interval: float,
) -> tuple[float, float]:
    """The shift pair the bar geometry predicts.

    A wave reaches the specimen ``d_inc / c_inc`` after it passes the
    incident gauge; the transmitted gauge sees it ``d_trs / c_trs``
    later, the incident gauge sees its reflection ``d_inc / c_inc``
    later.  Aligning the segments so each sample of the three traces
    belongs to the same instant at the specimen needs::

        shift_t = (raw_start_trs - raw_start_inc) - (d_inc/c_inc + d_trs/c_trs) / dt
        shift_r = (raw_start_ref - raw_start_inc) - 2 d_inc/c_inc / dt

    (the specimen's own transit, ~0.1 % of the bar transit, is left out).
    An elastic bar-on-bar test has no reflected pulse: without a
    ``reflected`` start, ``shift_r`` is ``0.0`` (the bars meet, so the
    same ``shift_t`` holds with no specimen in between).

    Parameters
    ----------
    raw_start : dict of str to int
        ``Segment.raw_start`` per pulse (``incident`` / ``transmitted``
        / ``reflected``; ``reflected`` absent for an elastic test):
        raw-trace index of each segment's sample 0.
    incident_gauge_distance, transmitted_gauge_distance : float
        Gauge-to-specimen distances (m).
    incident_wave_speed, transmitted_wave_speed : float
        Bar wave speeds (m/s); the acceptance checks pass the catalog
        values, not measured ones.
    sampling_interval : float
        Seconds per sample.

    Returns
    -------
    tuple of (float, float)
        ``(shift_t, shift_r)`` in samples (not rounded).
    """
    to_specimen = incident_gauge_distance / incident_wave_speed
    lag_t = (to_specimen + transmitted_gauge_distance / transmitted_wave_speed) / sampling_interval
    lag_r = 2.0 * to_specimen / sampling_interval
    shift_t = (raw_start["transmitted"] - raw_start["incident"]) - lag_t
    if "reflected" not in raw_start:
        return float(shift_t), 0.0
    shift_r = (raw_start["reflected"] - raw_start["incident"]) - lag_r
    return float(shift_t), float(shift_r)


def geometric_search_bounds(
    expected: tuple[float, float], sampling_interval: float,
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Search bounds centred on the geometric shift pair.

    Parameters
    ----------
    expected : tuple of (float, float)
        :func:`geometric_shifts`.
    sampling_interval : float
        Seconds per sample.

    Returns
    -------
    tuple of ((int, int), (int, int))
        ``(bounds_t, bounds_r)``: the expectation plus or minus
        :data:`GEOMETRIC_HALF_WIDTH_T_S` / :data:`GEOMETRIC_HALF_WIDTH_R_S`
        in samples.
    """
    half_t = int(round(GEOMETRIC_HALF_WIDTH_T_S / sampling_interval))
    half_r = int(round(GEOMETRIC_HALF_WIDTH_R_S / sampling_interval))
    t, r = (int(round(v)) for v in expected)
    return (t - half_t, t + half_t), (r - half_r, r + half_r)


class PulseAligner:
    """Align transmitted and reflected pulses using multi-criteria optimisation.

    Optimises integer sample shifts against a weighted sum of terms, each
    a similarity in [0, 1]:

    - toe    : the transmitted shift against T's toe laid on the
      incident's (:func:`~dynamat.mechanical.shpb.core.decision_rules.t_estimate`),
      ``1 / (1 + (gap / TOE_SCALE_SAMPLES)^2)``
    - timing : RMS of the crossing-time gaps of (transmitted +
      reflected) against the incident at 10/25/50/75 % of its peak
      (:class:`~dynamat.mechanical.shpb.core.decision_rules.EquilibriumTiming`),
      ``1 / (1 + (RMS / TIMING_SCALE_SAMPLES)^2)``
    - FBC    : Force Balance Coefficient (front vs back force)
    - CCC    : Lin's Concordance Correlation Coefficient (incident vs
      transmitted - reflected)
    - SRCV   : Strain Rate Coefficient of Variation
      (std(reflected) / mean(|reflected|), inverted via 1/(1+x))
    - NRMSE  : Normalised RMSE between incident and (transmitted -
      reflected), inverted via 1/(1+x)
    - ramp, linearity : the operator's criterion as shape (see Notes)

    Optimisation uses :func:`scipy.optimize.differential_evolution`
    over caller-supplied integer-shift bounds (integer trial vectors, no
    gradient polish); the four equilibrium metrics are evaluated only
    over the incident pulse's *linear region* (the loading ramp bounded
    by the steepest slope's ``k_linear`` fraction crossings, found on the
    leading edge: :meth:`scoring_region`).  Pass ``seed`` to repeat a
    search exactly.

    Parameters
    ----------
    bar_wave_speed : float
        Wave speed in the bar (mm/ms).
    specimen_height : float
        Initial specimen height (mm).  Currently held for API
        symmetry with downstream consumers; the optimisation itself
        only depends on the linear-region indices and the four
        fitness components.
    k_linear : float, default 0.35
        Fraction of steepest slope used to define the linear region
        of the incident pulse.  Typical 0.25-0.40.  The target
        gradient threshold is ``k_linear * min(grad)``, so **lower
        k_linear sets the threshold closer to zero and widens the
        region** (the falling edge spans further from the steepest-
        descent point before the gradient is allowed to recover);
        **higher k_linear narrows it**.  Surfaced 2026-05-18 — prior
        wording was inverted.
    weights : dict, optional
        Fitness component weights, keys :data:`WEIGHT_KEYS` (``'fbc'``,
        ``'ccc'``, ``'srcv'``, ``'nrmse'``, ``'ramp'``, ``'linearity'``,
        ``'toe'``, ``'timing'``; absent means 0).  Defaults to
        :data:`DEFAULT_WEIGHTS`; :data:`LEGACY_WEIGHTS` is the fitness
        before 2026-10-15.  A ``logger.warning`` is emitted at
        construction if the weights do not sum to 1.0 (within atol 0.01).
    front_threshold : float, default DEFAULT_FRONT_THRESHOLD (0.08)
        Fraction of peak |incident| that places t = 0 for the
        ``'linearity'`` term (:meth:`compute_aligned_time`).  Unused
        while that term's weight is 0; the ``'toe'`` term uses its own
        crossings, so the default fitness is independent of the t = 0
        threshold.
    strain_factors : tuple of (float, float) or None, optional
        Volts-to-strain factors of the incident and the transmission
        gauge
        (:func:`~dynamat.mechanical.shpb.core.stress_strain.gauge_conversion_factor`):
        the ``'toe'`` and ``'timing'`` terms compare pulses in absolute
        strain.  ``None`` compares the volts as they are, a fair
        approximation only when the two gauges match.

    Attributes
    ----------
    bar_wave_speed : float
        As above.
    specimen_height : float
        As above.
    k_linear : float
        As above.
    weights : dict
        Resolved weights (defaults applied).
    front_threshold : float
        As above.
    strain_factors : tuple of (float, float) or None
        As above.

    Notes
    -----
    **Why the timing terms decide (2026-10-15).**  FBC, CCC and NRMSE
    see only (transmitted - reflected) and SRCV only the reflected
    pulse, so in a wide box T and R slide together at near-equal
    fitness; and they score shape and amplitude over the mid-ramp, while
    the operator aligns by timing (T's toe on the incident's toe; the
    rising portions of T + R and I coincide).  On the 95
    operator-revised analyses the four-term optimum on the wide box
    (+/- N/2) was within 200 samples of the operator on 2 %, and it beat
    the operator's own pair on fitness everywhere.  ``'toe'`` judges T
    alone and breaks the ridge; ``'timing'`` then places R.  With
    :data:`DEFAULT_WEIGHTS` the wide-box optimum is within 200 samples
    (both shifts) on 76 % (the v2 rules, no search: 77 %; the
    operator's own scatter is T 176 / R 83 samples, session median).

    **The operator's criterion as shape.**  Aligning by hand, the
    operator (1) matches the rising linear portions of the incident and
    of (transmitted - reflected) on the equilibrium figure, then (2)
    nudges the shifts until the stress-strain curve starts with a
    near-straight portion after t = 0.  ``'ramp'`` scores (1) as shape:
    the correlation of the smoothed slopes of the two traces over the
    incident's leading edge (:meth:`_ramp_match`).  ``'linearity'``
    scores (2): R^2 of a straight line through 1-wave stress against
    1-wave strain from t = 0 to half the peak stress
    (:meth:`_initial_linearity`).  Both weight 0 by default
    (``dyn:hasRampMatchWeight``, ``dyn:hasInitialLinearityWeight``).
    :meth:`propose_front_threshold` proposes a t = 0 threshold from the
    measured rise time (reported, never applied).

    See Also
    --------
    PulseAligner.align : Three-pulse aligner (specimen tests).
    PulseAligner.align_elastic : Two-pulse aligner (bar-on-bar
        calibration; no specimen, no reflected pulse).
    PulseAligner.align_ensemble : The two-pass seeded ensemble of either.
    PulseAligner.compute_aligned_time : Centre time vector on the
        aligned incident-pulse rise.

    Examples
    --------
    >>> aligner = PulseAligner(
    ...     bar_wave_speed=4953.3,
    ...     specimen_height=6.5,
    ...     k_linear=0.35
    ... )
    >>> inc, trs, ref, shift_t, shift_r = aligner.align(
    ...     incident=inc_seg,
    ...     transmitted=trs_seg,
    ...     reflected=ref_seg,
    ...     time_vector=time_seg,
    ...     search_bounds_t=(1200, 1800),
    ...     search_bounds_r=(-2800, -2400)
    ... )
    """

    def __init__(
        self,
        bar_wave_speed: float,
        specimen_height: float,
        k_linear: float = 0.35,
        weights: dict[str, float] | None = None,
        front_threshold: float = DEFAULT_FRONT_THRESHOLD,
        strain_factors: tuple[float, float] | None = None,
    ):
        self.bar_wave_speed = bar_wave_speed
        self.specimen_height = specimen_height
        self.k_linear = k_linear
        self.front_threshold = front_threshold
        self.strain_factors = strain_factors
        self.weights = dict(weights) if weights else dict(DEFAULT_WEIGHTS)
        # (incident key, ramp-match window, t = 0 index), cached per incident
        self._incident_context: tuple[tuple, tuple[int, int], int] | None = None
        # (pulses key, toe target, EquilibriumTiming), cached per pulse set
        self._timing_context: tuple[tuple, int | None, object] | None = None

        # Validate weights
        if not np.isclose(sum(self.weights.values()), 1.0, atol=0.01):
            logger.warning(
                f"Weights sum to {sum(self.weights.values()):.3f}, not 1.0. "
                f"Consider normalizing weights for consistent fitness scaling."
            )

    @staticmethod
    def _find_linear_region(
        incident: np.ndarray, k_linear: float
    ) -> np.ndarray:
        """Return indices spanning the linear region of *incident*'s loading ramp.

        Finds the steepest point of the incident pulse's leading edge
        and walks outward in both directions to the first samples
        where the slope recovers to ``k_linear`` of that steepest
        slope.  The returned index range is the ramp used by
        :meth:`align` and :meth:`align_elastic` to evaluate the
        fitness function — restricting the optimisation to it
        focuses on the ramp where 1-wave/3-wave agreement is
        physically meaningful.

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (1D), either sign (a compressive incident is
            negative; its loading ramp is the falling edge).
        k_linear : float
            Fraction of steepest slope used to bound the linear
            region.  Typical 0.25-0.40.  The walk-out stops where the
            slope falls to ``k_linear * steepest``, so **lower k
            widens** the region and **higher k narrows** it.

        Returns
        -------
        np.ndarray
            ``np.arange(start, end)`` index array; empty for an
            all-zero incident.

        Notes
        -----
        Three steps, each fixing a failure seen on the 145 aligned
        tests of the 2026-10-13 corpus:

        1. **Leading edge only.**  The steepest point is searched where
           ``|incident|`` rises from :data:`_RAMP_LOW_FRAC` (10 %) to
           :data:`_RAMP_HIGH_FRAC` (90 %) of its peak, walking back from
           the peak as :meth:`compute_aligned_time` does.  The global
           steepest sample was the segmentation's amplitude-mask step
           (``hasSegmentThreshold``, 1 % of peak): a one-sample jump
           steeper than the real ramp, which gave a 3-sample region on
           121 tests.
        2. **Smoothed slope.**  The slope is the gradient of a moving
           average :data:`_RAMP_SMOOTH_FRAC` (5 %) of the edge long;
           raw gradients are noise-dominated on the ramp.
        3. **Walk-out** to ``k_linear`` of the steepest (smoothed)
           slope, as before.

        Corpus result: region length median 3 -> 1223 samples (10th /
        90th percentiles 3 / 883 -> 892 / 1990), never under 582; it
        covers a median 75 % of the 10-90 % edge and starts at a median
        13 % of peak, above the mask step.

        Shared between :meth:`align` (3-pulse specimen test) and
        :meth:`align_elastic` (2-pulse bar-on-bar calibration) so a
        single definition of "linear region" governs both fitness
        evaluations; :meth:`scoring_region` is its public face.
        """
        incident = np.asarray(incident, dtype=float)
        magnitude = np.abs(incident)
        if magnitude.size == 0 or not np.any(magnitude > 0):
            return np.arange(0)
        peak_idx = int(np.argmax(magnitude))
        # Work on the pulse with a positive peak: the ramp is then a rise.
        x = incident if incident[peak_idx] > 0 else -incident
        peak = x[peak_idx]

        below = np.flatnonzero(x[:peak_idx + 1] < _RAMP_LOW_FRAC * peak)
        edge_lo = int(below[-1]) + 1 if below.size else 0
        above = np.flatnonzero(x[edge_lo:peak_idx + 1] >= _RAMP_HIGH_FRAC * peak)
        edge_hi = edge_lo + int(above[0]) if above.size else peak_idx

        width = max(1, int(round(_RAMP_SMOOTH_FRAC * max(edge_hi - edge_lo, 1))))
        smoothed = uniform_filter1d(x, width) if width > 1 else x
        slope = np.gradient(smoothed)
        steepest = edge_lo + int(np.argmax(slope[edge_lo:edge_hi + 1]))
        threshold = k_linear * slope[steepest]

        flat_before = np.flatnonzero(slope[:steepest] <= threshold)
        start = int(flat_before[-1]) + 1 if flat_before.size else 0
        flat_after = np.flatnonzero(slope[steepest:] <= threshold)
        end = steepest + int(flat_after[0]) if flat_after.size else len(x)
        return np.arange(start, end)

    @staticmethod
    def scoring_region(incident: np.ndarray, k_linear: float) -> tuple[int, int]:
        """The ``[start, end)`` sample range the alignment fitness is scored over.

        Public face of the linear-region search, for callers that show
        or check the region: the wizard's alignment page displays it,
        the SHPB acceptance checks require it to be long enough.

        Parameters
        ----------
        incident : np.ndarray
            The incident pulse (segmented; alignment never shifts it).
        k_linear : float
            As on :class:`PulseAligner`.

        Returns
        -------
        tuple of (int, int)
            ``(start, end)``; ``(0, 0)`` for an all-zero incident.
        """
        idx = PulseAligner._find_linear_region(incident, k_linear)
        if idx.size == 0:
            return 0, 0
        return int(idx[0]), int(idx[-1]) + 1

    @staticmethod
    def _shift_signal(signal: np.ndarray, shift: int) -> np.ndarray:
        """Apply zero-padded shift to signal.

        Parameters
        ----------
        signal : np.ndarray
            Input signal.
        shift : int
            Shift amount (positive = right, negative = left).

        Returns
        -------
        np.ndarray
            Shifted signal (same height, zero-padded).
        """
        n = len(signal)
        s = int(round(shift))
        if s > 0:
            return np.concatenate((np.zeros(s), signal))[:n]
        elif s < 0:
            return np.concatenate((signal[-s:], np.zeros(-s)))[:n]
        else:
            return signal.copy()

    @staticmethod
    def _force_balance_coefficient(
        inc: np.ndarray,
        trs: np.ndarray,
        ref: np.ndarray,
        idx: np.ndarray
    ) -> float:
        """Force Balance Coefficient over the linear region.

        FBC = 1 - mean(|front - back| / max(front, back))
        where front = |inc|, back = |trs - ref|.

        Parameters
        ----------
        inc, trs, ref : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            FBC in [0, 1]. 1.0 = perfect balance.
        """
        front = np.abs(inc[idx])
        back = np.abs(trs[idx] - ref[idx])
        denom = np.maximum(front, back)
        # Avoid division by zero where both signals are zero
        mask = denom > 0
        if not np.any(mask):
            return 0.0
        ratios = np.zeros_like(front)
        ratios[mask] = np.abs(front[mask] - back[mask]) / denom[mask]
        return float(1.0 - np.mean(ratios))

    @staticmethod
    def _concordance_correlation(
        inc: np.ndarray,
        trs: np.ndarray,
        ref: np.ndarray,
        idx: np.ndarray
    ) -> float:
        """Lin's Concordance Correlation Coefficient.

        CCC of incident vs (transmitted - reflected) over the linear region.

        Parameters
        ----------
        inc, trs, ref : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            CCC in [-1, 1]. 1.0 = perfect agreement.
        """
        x = inc[idx]
        y = trs[idx] - ref[idx]
        mx, my = np.mean(x), np.mean(y)
        sx, sy = np.std(x), np.std(y)
        if sx == 0 or sy == 0:
            return -1.0
        sxy = np.mean((x - mx) * (y - my))
        ccc = (2.0 * sxy) / (sx**2 + sy**2 + (mx - my)**2)
        return float(ccc)

    @staticmethod
    def _strain_rate_cv(
        ref: np.ndarray,
        idx: np.ndarray
    ) -> float:
        """Strain Rate Coefficient of Variation over the linear region.

        SRCV = std(ref[idx]) / mean(|ref[idx]|).
        The 2c/L factor cancels in the ratio.

        Parameters
        ----------
        ref : np.ndarray
            Reflected pulse array.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            SRCV in [0, inf). 0.0 = perfectly constant strain rate.
        """
        r = ref[idx]
        mean_abs = np.mean(np.abs(r))
        if mean_abs == 0:
            return float('inf')
        return float(np.std(r) / mean_abs)

    @staticmethod
    def _normalized_rmse(
        inc: np.ndarray,
        trs: np.ndarray,
        ref: np.ndarray,
        idx: np.ndarray
    ) -> float:
        """Normalized RMSE between incident and (transmitted - reflected).

        NRMSE = RMSE(inc, trs-ref) / mean(|trs-ref|).

        Parameters
        ----------
        inc, trs, ref : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            NRMSE in [0, inf). 0.0 = perfect match.
        """
        x = inc[idx]
        y = trs[idx] - ref[idx]
        rmse = float(np.sqrt(np.mean((x - y) ** 2)))
        mean_abs_y = np.mean(np.abs(y))
        if mean_abs_y == 0:
            return float('inf')
        return rmse / mean_abs_y

    def _fitness_function(
        self,
        shifts: Sequence[float],
        inc: np.ndarray,
        trs: np.ndarray,
        ref: np.ndarray,
        idx: np.ndarray,
        time: np.ndarray
    ) -> float:
        """Negative fitness for minimization.

        The weighted sum of :meth:`_terms` (each a similarity in [0, 1])
        with :attr:`weights`; only the weighted terms are computed.

        Parameters
        ----------
        shifts : Sequence[float]
            [shift_transmitted, shift_reflected].
        inc, trs, ref : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Linear region indices.
        time : np.ndarray
            Time vector (unused, kept for DE args compatibility).

        Returns
        -------
        float
            Negative weighted fitness (lower is better).
        """
        weighted = {k: w for k, w in self.weights.items() if w}
        terms = self._terms(int(round(shifts[0])), int(round(shifts[1])), inc, trs, ref, idx, weighted)
        fitness = sum(w * terms[k] for k, w in weighted.items())
        return -fitness if not np.isnan(fitness) else 1e3

    def _terms(
        self, shift_t: int, shift_r: int, inc: np.ndarray, trs: np.ndarray, ref: np.ndarray,
        idx: np.ndarray, keys,
    ) -> dict[str, float]:
        """The fitness terms named in *keys* at one shift pair, as similarities in [0, 1].

        The four equilibrium metrics read only the scoring region, so
        only those samples are shifted (:meth:`_shifted_at`, equal to
        ``_shift_signal(x, s)[idx]``); ``ramp`` and ``linearity`` need
        the whole shifted pulses, ``toe`` and ``timing`` the strain
        context (:meth:`_timing_for`).
        """
        out: dict[str, float] = {}
        if {'fbc', 'ccc', 'srcv', 'nrmse'} & set(keys):
            local = np.arange(idx.size)
            i_w = np.asarray(inc, dtype=float)[idx]
            t_w = self._shifted_at(trs, shift_t, idx)
            r_w = self._shifted_at(ref, shift_r, idx)
            if 'fbc' in keys:
                out['fbc'] = self._force_balance_coefficient(i_w, t_w, r_w, local)
            if 'ccc' in keys:
                out['ccc'] = max(0.0, self._concordance_correlation(i_w, t_w, r_w, local))
            if 'srcv' in keys:
                out['srcv'] = 1.0 / (1.0 + self._strain_rate_cv(r_w, local))
            if 'nrmse' in keys:
                out['nrmse'] = 1.0 / (1.0 + self._normalized_rmse(i_w, t_w, r_w, local))
        if 'ramp' in keys or 'linearity' in keys:
            T = self._shift_signal(trs, shift_t)
            R = self._shift_signal(ref, shift_r)
            window, t0 = self._context_for(inc)
            if 'ramp' in keys:
                out['ramp'] = self._ramp_match(inc, T - R, window)
            if 'linearity' in keys:
                out['linearity'] = self._initial_linearity(T, R, t0)
        if 'toe' in keys or 'timing' in keys:
            target, timing = self._timing_for(inc, trs, ref)
            if 'toe' in keys:
                out['toe'] = 0.0 if target is None else _similarity(shift_t - target, TOE_SCALE_SAMPLES)
            if 'timing' in keys:
                out['timing'] = _similarity(timing(shift_t, shift_r), TIMING_SCALE_SAMPLES)
        return out

    @staticmethod
    def _shifted_at(signal: np.ndarray, shift: int, idx: np.ndarray) -> np.ndarray:
        """``_shift_signal(signal, shift)[idx]`` without shifting the whole pulse."""
        j = np.asarray(idx) - int(round(shift))
        out = np.zeros(j.size)
        ok = (j >= 0) & (j < len(signal))
        out[ok] = np.asarray(signal, dtype=float)[j[ok]]
        return out

    def _timing_for(self, inc: np.ndarray, trs: np.ndarray, ref: np.ndarray | None):
        """``(toe target, EquilibriumTiming)`` of the pulses, cached per pulse set.

        The pulses go to positive-convention strain with
        :attr:`strain_factors` (volts-to-strain of the incident and the
        transmission gauge; ``None``: the volts as they are, a fair
        approximation only when the two gauges match).  *ref* ``None``
        (an elastic test) times T alone against the incident.
        """
        from . import decision_rules as rules

        key = tuple((id(a), len(a), float(np.sum(np.abs(a)))) if a is not None else None
                    for a in (inc, trs, ref))
        if self._timing_context is None or self._timing_context[0] != key:
            k_i, k_t = self.strain_factors or (1.0, 1.0)
            reflected = np.zeros(len(inc)) if ref is None else ref
            I, T, R = rules.to_positive_strain(inc, trs, reflected, k_i, k_t)
            try:
                target: int | None = rules.t_estimate(I, T)[0]
            except (ValueError, IndexError):   # T never reaches a toe level: no target
                logger.debug("No toe estimate for these pulses; the 'toe' term is 0")
                target = None
            # Bar on bar, T is I times the transmission coefficient (0.9-1.1):
            # timed at I's peak scale, or a T under 0.9 I would never be timed.
            peak_t = float(np.max(T)) if T.size else 0.0
            timed_t = T * (float(np.max(I)) / peak_t) if ref is None and peak_t > 0 else T
            self._timing_context = (key, target, rules.EquilibriumTiming(I, timed_t, R))
        return self._timing_context[1], self._timing_context[2]

    def toe_target(self, incident: np.ndarray, transmitted: np.ndarray) -> int | None:
        """The transmitted shift the ``'toe'`` term scores against (:func:`decision_rules.t_estimate`).

        Parameters
        ----------
        incident, transmitted : np.ndarray
            Segmented pulses (volts, unshifted).

        Returns
        -------
        int or None
            ``None`` when T never reaches a toe level.
        """
        return self._timing_for(incident, transmitted, None)[0]

    def score_terms(
        self,
        shift_t: int,
        shift_r: int,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray,
        idx: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Every term of the fitness at one shift pair, as similarities in [0, 1].

        For diagnostics (the acceptance checks' score map, the corpus
        comparisons): the weighted sum of these with :attr:`weights` is
        the fitness :meth:`align` maximises.

        Parameters
        ----------
        shift_t, shift_r : int
            The shift pair.
        incident, transmitted, reflected : np.ndarray
            Segmented pulses (unshifted).
        idx : np.ndarray or None, optional
            Linear-region indices; ``None`` computes them.

        Returns
        -------
        dict of str to float
            ``fbc``, ``ccc``, ``srcv``, ``nrmse``, ``ramp``,
            ``linearity``, ``toe``, ``timing`` (CCC clipped at 0, SRCV
            and NRMSE through ``1 / (1 + x)``, the two timing terms
            through ``1 / (1 + (gap / scale)^2)``) and ``fitness`` (the
            weighted sum).
        """
        if idx is None:
            idx = self._find_linear_region(incident, self.k_linear)
        terms = self._terms(int(shift_t), int(shift_r), incident, transmitted, reflected, idx, WEIGHT_KEYS)
        terms['fitness'] = float(sum(self.weights.get(k, 0.0) * v for k, v in terms.items()))
        return terms

    def fitness(
        self,
        shift_t: int,
        shift_r: int,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray | None = None,
    ) -> float:
        """The fitness the search maximises, at one shift pair.

        The value :meth:`align` (a specimen test) or :meth:`align_elastic`
        (*reflected* ``None``) reaches at its result: the negated objective
        of their :func:`differential_evolution` call at this pair, so the
        chosen run's fitness is recorded without re-running the search.

        Parameters
        ----------
        shift_t, shift_r : int
            The shift pair (*shift_r* ignored on an elastic test).
        incident, transmitted : np.ndarray
            Segmented pulses (unshifted).
        reflected : np.ndarray or None, optional
            ``None`` for an elastic bar-on-bar test.

        Returns
        -------
        float
            The weighted fitness (higher is better).
        """
        idx = self._find_linear_region(incident, self.k_linear)
        if reflected is None:
            return float(-self._elastic_fitness([shift_t], incident, transmitted, idx))
        return float(-self._fitness_function([shift_t, shift_r], incident, transmitted, reflected, idx,
                                             np.empty(0)))

    def _context_for(self, incident: np.ndarray) -> tuple[tuple[int, int], int]:
        """The incident's ramp-match window and t = 0 index, cached per incident array."""
        # id alone could be reused by a new array once the old one is freed.
        key = (id(incident), len(incident), float(np.sum(np.abs(incident))))
        if self._incident_context is None or self._incident_context[0] != key:
            magnitude = np.abs(np.asarray(incident, dtype=float))
            peak_idx = int(np.argmax(magnitude)) if magnitude.size else 0
            peak = magnitude[peak_idx] if magnitude.size else 0.0
            below = np.flatnonzero(magnitude[:peak_idx + 1] < _RAMP_LOW_FRAC * peak)
            lo = int(below[-1]) + 1 if below.size else 0
            above = np.flatnonzero(magnitude[lo:peak_idx + 1] >= _RAMP_HIGH_FRAC * peak)
            hi = lo + int(above[0]) if above.size else peak_idx
            pad = int(round(_RAMP_MATCH_PAD_FRAC * max(hi - lo, 1)))
            window = (max(0, lo - pad), min(len(magnitude), hi + pad + 1))
            _, t0 = self.compute_aligned_time(incident, 1.0, front_thresh=self.front_threshold)
            self._incident_context = (key, window, int(t0))
        return self._incident_context[1], self._incident_context[2]

    @staticmethod
    def _ramp_match(
        incident: np.ndarray, back: np.ndarray, window: tuple[int, int],
    ) -> float:
        """How well the rising portion of (transmitted - reflected) matches the incident's.

        The correlation (Pearson) of the two smoothed slopes over
        *window* (the incident's leading edge, padded), clipped at 0:
        1 when the ramps coincide in time and shape, whatever their
        amplitudes (FBC / NRMSE weigh amplitude).

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse.
        back : np.ndarray
            Shifted transmitted minus shifted reflected.
        window : tuple of (int, int)
            ``[start, end)`` sample range compared.

        Returns
        -------
        float
            Similarity in [0, 1].
        """
        start, end = window
        if end - start < 3:
            return 0.0
        width = max(1, int(round(_RAMP_SMOOTH_FRAC * (end - start))))
        a = np.gradient(uniform_filter1d(np.asarray(incident[start:end], dtype=float), width))
        b = np.gradient(uniform_filter1d(np.asarray(back[start:end], dtype=float), width))
        sa, sb = np.std(a), np.std(b)
        if sa == 0 or sb == 0:
            return 0.0
        corr = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
        return max(0.0, corr)

    @staticmethod
    def _initial_linearity(transmitted: np.ndarray, reflected: np.ndarray, t0: int) -> float:
        """How straight the stress-strain curve starts after t = 0.

        1-wave stress is proportional to the transmitted strain and
        1-wave strain to the running integral of the reflected strain,
        so the shape of the curve needs no bar or specimen constants.
        From *t0* to where the stress first reaches
        :data:`_LINEARITY_STRESS_FRAC` of its peak, the score is the R^2
        of a straight line through stress against strain.  A reflected
        pulse that starts too early leaves a strain "toe" with no
        stress; one that starts too late, a stress jump with no strain;
        both bend the start of the curve.

        Parameters
        ----------
        transmitted, reflected : np.ndarray
            Shifted pulses (either sign each).
        t0 : int
            The t = 0 sample (:meth:`compute_aligned_time`).

        Returns
        -------
        float
            R^2 in [0, 1]; 0 when the portion has fewer than
            :data:`_LINEARITY_MIN_SAMPLES` samples.
        """
        trs = np.asarray(transmitted, dtype=float)[t0:]
        ref = np.asarray(reflected, dtype=float)[t0:]
        if trs.size < _LINEARITY_MIN_SAMPLES:
            return 0.0
        stress = trs * (1.0 if trs[int(np.argmax(np.abs(trs)))] >= 0 else -1.0)
        peak = float(np.max(stress))
        if peak <= 0:
            return 0.0
        reached = np.flatnonzero(stress >= _LINEARITY_STRESS_FRAC * peak)
        stop = int(reached[0]) + 1 if reached.size else stress.size
        if stop < _LINEARITY_MIN_SAMPLES:
            return 0.0
        ref_sign = 1.0 if ref[int(np.argmax(np.abs(ref)))] >= 0 else -1.0
        strain = np.cumsum(ref_sign * ref[:stop])
        y = stress[:stop]
        sx, sy = np.std(strain), np.std(y)
        if sx == 0 or sy == 0:
            return 0.0
        r = float(np.mean((strain - strain.mean()) * (y - y.mean())) / (sx * sy))
        return r * r

    @staticmethod
    def propose_front_threshold(rise_time_s: float | None) -> float:
        """A t = 0 threshold from the incident's measured rise time.

        A thicker pulse shaper lengthens the incident's rise, and an
        early t = 0 then sets the shaper's slow start into the strain as
        a micro-strain "toe" the material never showed.  The proposal
        scales the default threshold (0.08, which suits the 381 um
        copper shaper's 16.2 us rise) with the rise time, never below
        the default and never above :data:`_MAX_PROPOSED_FRONT_THRESHOLD`:
        18.8 us (508 um) gives 0.093, 28.4 us (635 um) 0.140.

        Parameters
        ----------
        rise_time_s : float or None
            The incident's 10-85 % rise time in seconds
            (:meth:`PulseDetector.calculate_rise_time`); ``None`` or
            non-positive returns the default.

        Returns
        -------
        float
            Fraction of peak |incident| for
            :meth:`compute_aligned_time`.

        Notes
        -----
        A proposal, reported beside the operator's threshold; nothing
        applies it on its own.  On the 2026-10-13 corpus the stored
        thresholds do not track the shaper (22 of 24 tests with the
        635 um shaper used 0.08), so this cannot be fitted to past
        choices; it encodes the operator's stated practice instead.
        """
        if not rise_time_s or rise_time_s <= 0:
            return DEFAULT_FRONT_THRESHOLD
        scaled = DEFAULT_FRONT_THRESHOLD * rise_time_s / _REFERENCE_RISE_TIME_S
        return float(min(_MAX_PROPOSED_FRONT_THRESHOLD, max(DEFAULT_FRONT_THRESHOLD, scaled)))

    def align(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray,
        time_vector: np.ndarray,
        search_bounds_t: tuple[int, int] | None = None,
        search_bounds_r: tuple[int, int] | None = None,
        debug: bool = False,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Align transmitted and reflected pulses to incident.

        Uses differential evolution to find optimal integer shifts that
        maximize physical equilibrium between 1-wave and 3-wave analysis.

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (reference, not shifted).
        transmitted : np.ndarray
            Transmitted pulse to align.
        reflected : np.ndarray
            Reflected pulse to align.
        time_vector : np.ndarray
            Time axis (ms), same height as pulses.
        search_bounds_t : tuple[int, int], optional
            Search bounds for transmitted shift (min, max) in samples.
            Defaults to ±N/2 where N is pulse height.
        search_bounds_r : tuple[int, int], optional
            Search bounds for reflected shift (min, max) in samples.
            Defaults to ±N/2.
        debug : bool
            Print optimization diagnostics.
        seed : int or None, optional
            Seed of the differential-evolution search
            (the chosen run's ``dyn:hasSeed``).  The same seed on the same
            pulses and bounds returns the same shifts; ``None`` draws
            fresh entropy (unrepeatable, the pre-2026-10-13 behaviour).

        Returns
        -------
        inc_aligned : np.ndarray
            Incident pulse (unchanged).
        trs_aligned : np.ndarray
            Transmitted pulse shifted.
        ref_aligned : np.ndarray
            Reflected pulse shifted.
        shift_t : int
            Optimal transmitted shift (samples).
        shift_r : int
            Optimal reflected shift (samples).

        Raises
        ------
        ValueError
            If input arrays have different heights, or the incident has
            no loading ramp to score (all zero).
        """
        # Validate inputs
        N = len(incident)
        if not (len(transmitted) == len(reflected) == len(time_vector) == N):
            msg = (
                f"All inputs must have same length. Got: "
                f"incident={len(incident)}, transmitted={len(transmitted)}, "
                f"reflected={len(reflected)}, time={len(time_vector)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        # Default search bounds
        if search_bounds_t is None:
            search_bounds_t = (-N // 2, N // 2)
        if search_bounds_r is None:
            search_bounds_r = (-N // 2, N // 2)

        # Find linear region of incident pulse
        idx_linear = self._find_linear_region(incident, self.k_linear)
        if idx_linear.size == 0:
            raise ValueError("The incident pulse has no loading ramp to score (all zero)")

        if debug:
            if len(idx_linear) > 0:
                logger.debug(
                    f"Linear region: [{idx_linear[0]}, {idx_linear[-1] + 1}] "
                    f"({len(idx_linear)} points)"
                )
            logger.debug(
                f"Search bounds: transmitted={search_bounds_t}, "
                f"reflected={search_bounds_r}"
            )

        # Run differential evolution
        bounds = [tuple(int(v) for v in search_bounds_t), tuple(int(v) for v in search_bounds_r)]
        result = differential_evolution(
            self._fitness_function,
            bounds,
            args=(incident, transmitted, reflected, idx_linear, time_vector),
            strategy=_DE_STRATEGY,
            popsize=DE_POPSIZE,
            maxiter=_DE_MAXITER,
            tol=_DE_TOL,
            polish=False,
            integrality=[True, True],
            disp=debug,
            rng=seed,
        )

        # Extract optimal shifts
        shift_t, shift_r = map(lambda x: int(round(x)), result.x)

        if debug:
            logger.debug(
                f"Optimal shifts: transmitted={shift_t:+d}, "
                f"reflected={shift_r:+d} samples"
            )
            logger.debug(f"Final fitness: {-result.fun:.6f}")

        # Apply shifts and return
        inc_aligned = incident.copy()
        trs_aligned = self._shift_signal(transmitted, shift_t)
        ref_aligned = self._shift_signal(reflected, shift_r)

        return inc_aligned, trs_aligned, ref_aligned, shift_t, shift_r

    @classmethod
    def apply_shifts(
        cls,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray | None,
        shift_t: int,
        shift_r: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Apply *stored* integer shifts without running the alignment search.

        The reproducible counterpart to :meth:`align`: given the shift values
        an earlier search already found (persisted on the test's
        test as ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``),
        re-apply them deterministically.  This is
        what a headless reprocessor must use — re-running :meth:`align` would
        re-run the stochastic :func:`differential_evolution` search (unseeded
        on every test aligned before 2026-10-13) and drift every downstream
        metric.

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (reference, returned unchanged).
        transmitted : np.ndarray
            Transmitted pulse; shifted by *shift_t*.
        reflected : np.ndarray or None
            Reflected pulse; shifted by *shift_r*.  ``None`` for the elastic
            two-pulse case, in which case the third return is ``None``.
        shift_t, shift_r : int
            Stored sample shifts (positive = right), as returned by
            :meth:`align` / :meth:`align_elastic`.

        Returns
        -------
        tuple of (np.ndarray, np.ndarray, np.ndarray or None)
            ``(incident_copy, transmitted_shifted, reflected_shifted)``.

        See Also
        --------
        PulseAligner.align : the stochastic search that produces the shifts.
        """
        inc_aligned = incident.copy()
        trs_aligned = cls._shift_signal(transmitted, shift_t)
        ref_aligned = (
            cls._shift_signal(reflected, shift_r) if reflected is not None else None
        )
        return inc_aligned, trs_aligned, ref_aligned

    # ------------------------------------------------------------------
    # Elastic (bar-to-bar) alignment — 2-pulse variant
    # ------------------------------------------------------------------

    @staticmethod
    def _elastic_ncc(
        inc: np.ndarray,
        trs: np.ndarray,
        idx: np.ndarray,
    ) -> float:
        """Normalized cross-correlation between incident and transmitted.

        Parameters
        ----------
        inc, trs : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            NCC in [-1, 1]. 1.0 = perfect correlation.
        """
        x = inc[idx]
        y = trs[idx]
        mx, my = np.mean(x), np.mean(y)
        sx, sy = np.std(x), np.std(y)
        if sx == 0 or sy == 0:
            return 0.0
        return float(np.mean((x - mx) * (y - my)) / (sx * sy))

    @staticmethod
    def _elastic_nrmse(
        inc: np.ndarray,
        trs: np.ndarray,
        idx: np.ndarray,
    ) -> float:
        """Amplitude-normalized NRMSE between incident and transmitted.

        Scales transmitted to match incident amplitude before computing
        RMSE, so the metric measures shape similarity not amplitude.

        Parameters
        ----------
        inc, trs : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Indices to evaluate (linear region).

        Returns
        -------
        float
            NRMSE in [0, inf). 0.0 = perfect shape match.
        """
        x = inc[idx]
        y = trs[idx]
        # Scale transmitted to incident amplitude
        peak_x = np.max(np.abs(x))
        peak_y = np.max(np.abs(y))
        if peak_y == 0 or peak_x == 0:
            return float('inf')
        alpha = peak_x / peak_y
        y_scaled = y * alpha
        rmse = float(np.sqrt(np.mean((x - y_scaled) ** 2)))
        return rmse / np.mean(np.abs(x))

    def _elastic_fitness(
        self,
        shifts: Sequence[float],
        inc: np.ndarray,
        trs: np.ndarray,
        idx: np.ndarray,
    ) -> float:
        """Negative fitness for elastic 2-pulse alignment (minimization).

        ``w_toe * toe + w_timing * timing + (1 - w_toe - w_timing) *
        (0.5 NCC + 0.5 NRMSE similarity)``, the two weights being
        :attr:`weights` ``'toe'`` and ``'timing'`` (absent: 0, the
        historical NCC + NRMSE blend).  ``toe`` is the specimen term
        (T's toe on the incident's); ``timing`` times T alone against the
        incident at the four levels, T scaled to the incident's peak (bar
        on bar, T is the incident times the transmission coefficient).

        Parameters
        ----------
        shifts : Sequence[float]
            [shift_transmitted].
        inc, trs : np.ndarray
            Pulse arrays.
        idx : np.ndarray
            Linear region indices.

        Returns
        -------
        float
            Negative weighted fitness (lower is better).
        """
        shift_t = int(round(shifts[0]))
        w_toe = float(self.weights.get('toe') or 0.0)
        w_timing = float(self.weights.get('timing') or 0.0)
        w_shape = max(0.0, 1.0 - w_toe - w_timing)
        fitness = 0.0
        if w_shape:
            local = np.arange(idx.size)
            i_w = np.asarray(inc, dtype=float)[idx]
            t_w = self._shifted_at(trs, shift_t, idx)
            sim_ncc = max(0.0, self._elastic_ncc(i_w, t_w, local))
            sim_nrmse = 1.0 / (1.0 + self._elastic_nrmse(i_w, t_w, local))
            fitness += w_shape * (0.5 * sim_ncc + 0.5 * sim_nrmse)
        if w_toe or w_timing:
            target, timing = self._timing_for(inc, trs, None)
            if w_toe and target is not None:
                fitness += w_toe * _similarity(shift_t - target, TOE_SCALE_SAMPLES)
            if w_timing:
                fitness += w_timing * _similarity(timing(shift_t, 0), TIMING_SCALE_SAMPLES)
        return -fitness if not np.isnan(fitness) else 1e3

    def align_elastic(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        time_vector: np.ndarray,
        search_bounds_t: tuple[int, int] | None = None,
        debug: bool = False,
        seed: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Align transmitted pulse to incident for elastic bar-to-bar tests.

        Uses differential evolution with a 1-D search (transmitted shift
        only) and a 2-pulse fitness function (NCC + NRMSE) that measures
        shape similarity between incident and transmitted.

        Parameters
        ----------
        incident : np.ndarray
            Incident pulse (reference, not shifted).
        transmitted : np.ndarray
            Transmitted pulse to align.
        time_vector : np.ndarray
            Time axis (ms), same length as pulses.
        search_bounds_t : tuple[int, int], optional
            Search bounds for transmitted shift (min, max) in samples.
            Defaults to ±N/2 where N is pulse length.
        debug : bool
            Print optimization diagnostics.
        seed : int or None, optional
            Seed of the search, as in :meth:`align`.

        Returns
        -------
        inc_aligned : np.ndarray
            Incident pulse (unchanged).
        trs_aligned : np.ndarray
            Transmitted pulse shifted.
        shift_t : int
            Optimal transmitted shift (samples).

        Raises
        ------
        ValueError
            If input arrays have different lengths.
        """
        N = len(incident)
        if len(transmitted) != N or len(time_vector) != N:
            msg = (
                f"All inputs must have same length. Got: "
                f"incident={N}, transmitted={len(transmitted)}, "
                f"time={len(time_vector)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        if search_bounds_t is None:
            search_bounds_t = (-N // 2, N // 2)

        # Find linear region of incident pulse (shared with 3-pulse path)
        idx_linear = self._find_linear_region(incident, self.k_linear)
        if idx_linear.size == 0:
            raise ValueError("The incident pulse has no loading ramp to score (all zero)")

        if debug:
            if len(idx_linear) > 0:
                logger.debug(
                    f"Elastic alignment — linear region: "
                    f"[{idx_linear[0]}, {idx_linear[-1] + 1}] "
                    f"({len(idx_linear)} points)"
                )
            logger.debug(f"Search bounds: transmitted={search_bounds_t}")

        # 1-D differential evolution
        bounds = [tuple(int(v) for v in search_bounds_t)]
        result = differential_evolution(
            self._elastic_fitness,
            bounds,
            args=(incident, transmitted, idx_linear),
            strategy=_DE_STRATEGY,
            popsize=DE_POPSIZE,
            maxiter=_DE_MAXITER,
            tol=_DE_TOL,
            polish=False,
            integrality=[True],
            disp=debug,
            rng=seed,
        )

        shift_t = int(round(result.x[0]))

        if debug:
            logger.debug(f"Optimal transmitted shift: {shift_t:+d} samples")
            logger.debug(f"Final fitness: {-result.fun:.6f}")

        inc_aligned = incident.copy()
        trs_aligned = self._shift_signal(transmitted, shift_t)

        return inc_aligned, trs_aligned, shift_t

    def align_ensemble(
        self,
        incident: np.ndarray,
        transmitted: np.ndarray,
        reflected: np.ndarray | None,
        time_vector: np.ndarray,
        search_bounds_t: tuple[int, int],
        search_bounds_r: tuple[int, int] | None = None,
        *,
        seed: int = 1,
        n_pass1: int = ENSEMBLE_PASS1_RUNS,
        n_pass2: int = ENSEMBLE_PASS2_RUNS,
        widen: bool = True,
    ) -> EnsembleAlignment:
        """Two-pass seeded ensemble of :meth:`align` (or :meth:`align_elastic`).

        Pass 1 runs *n_pass1* seeded searches (seeds ``seed`` ...) on the
        given box.  When their median sits on a bound of a searched axis
        and *widen* is set, the box is widened once (x
        :data:`_WIDEN_FACTOR` about its centre, never past +/- N/2) and
        pass 1 re-runs; a median still on a bound (or on the first hit
        without *widen*) stops there with a ``"bounds"`` ask, the operator
        deciding.  Pass 2 runs *n_pass2* seeded searches (the next seeds)
        on a box centred on pass 1's median, half-width per axis
        ``clip(_PASS2_SPREAD_FACTOR * pass-1 std, _PASS2_HALF_MIN,
        _PASS2_HALF_MAX)``, inside pass 1's box.  The choice is the
        pass-2 member closest to the pass-2 median: a real seeded search,
        so one :meth:`align` with its seed on the pass-2 box replays it
        exactly.  Bounds pinned on every searched axis (shifts set by
        hand) run one search, no ensemble.

        Parameters
        ----------
        incident, transmitted : np.ndarray
            Segmented pulses (volts).
        reflected : np.ndarray or None
            ``None`` for an elastic bar-on-bar test (one shift, T).
        time_vector : np.ndarray
            Time axis, same length as the pulses.
        search_bounds_t : tuple of (int, int)
            Pass 1's transmitted box.
        search_bounds_r : tuple of (int, int) or None, optional
            Pass 1's reflected box (ignored on an elastic test).
        seed : int, optional
            The first seed; members take ``seed``, ``seed + 1``, ...
        n_pass1, n_pass2 : int, optional
            Members per pass.  ``n_pass1=1, n_pass2=0`` is one seeded
            search on the box, nothing judged: the replay of a stored
            search.
        widen : bool, optional
            Widen a pass-1 box whose median sits on a bound once.  The
            callers set it for a box they chose automatically, not for a
            box an operator or a caller gave.

        Returns
        -------
        EnsembleAlignment
        """
        from . import decision_rules as rules

        elastic = reflected is None
        n = len(incident)
        limit = (-(n // 2), n // 2)

        def run_pass(bounds_t, bounds_r, seeds):
            shifts = []
            for s in seeds:
                if elastic:
                    st = int(self.align_elastic(incident, transmitted, time_vector,
                                                search_bounds_t=bounds_t, seed=s)[2])
                    shifts.append((st, 0))
                else:
                    *_, st, sr = self.align(incident, transmitted, reflected, time_vector,
                                            search_bounds_t=bounds_t, search_bounds_r=bounds_r, seed=s)
                    shifts.append((int(st), int(sr)))
            return SearchPass(tuple(bounds_t), tuple(bounds_r), tuple(seeds), tuple(shifts))

        def chosen(p: SearchPass, passes, widened=False, asks=()):
            k = p.closest_to_median()
            st, sr = p.shifts[k]
            return EnsembleAlignment(st, sr, p.seeds[k], p.bounds_t, p.bounds_r, tuple(passes),
                                     widened, tuple(asks))

        b_t = tuple(int(v) for v in search_bounds_t)
        b_r = (0, 0) if elastic else tuple(int(v) for v in (search_bounds_r or limit))
        if b_t[0] == b_t[1] and (elastic or b_r[0] == b_r[1]):
            single = run_pass(b_t, b_r, (int(seed),))
            return chosen(single, (single,))

        seeds1 = tuple(int(seed) + k for k in range(n_pass1))
        passes = [run_pass(b_t, b_r, seeds1)]
        if n_pass2 <= 0:                     # pass 1 alone: a replay, nothing judged
            return chosen(passes[0], passes)
        widened = False
        if any(passes[-1].on_bound()):
            if widen:
                b_t, b_r = (_widen(b_t, limit), b_r if elastic else _widen(b_r, limit))
                passes.append(run_pass(b_t, b_r, seeds1))
                widened = True
            if not widen or any(passes[-1].on_bound()):
                p = passes[-1]
                ask = rules.make_ask(
                    "bounds",
                    f"the pass-1 median ({p.median[0]:.0f}, {p.median[1]:.0f}) sits on a bound of "
                    f"T {list(p.bounds_t)}" + ("" if elastic else f", R {list(p.bounds_r)}")
                    + (" after widening once" if widened else ""),
                    pass1=p.to_dict())
                return chosen(p, passes, widened, (ask,))

        p1 = passes[-1]
        centre = p1.median
        boxes = []
        for value, std, (lo, hi) in zip(centre, p1.spread, (p1.bounds_t, p1.bounds_r)):
            half = int(np.ceil(np.clip(_PASS2_SPREAD_FACTOR * std, _PASS2_HALF_MIN, _PASS2_HALF_MAX)))
            c = int(round(value))
            boxes.append((lo, hi) if lo == hi else (max(lo, c - half), min(hi, c + half)))
        b2_t = boxes[0]
        b2_r = (0, 0) if elastic else boxes[1]
        seeds2 = tuple(int(seed) + n_pass1 + k for k in range(n_pass2))
        passes.append(run_pass(b2_t, b2_r, seeds2))
        return chosen(passes[-1], passes, widened)

    @staticmethod
    def compute_aligned_time(
        incident: np.ndarray,
        dt: float,
        front_thresh: float = DEFAULT_FRONT_THRESHOLD,
    ) -> tuple[np.ndarray, int]:
        """Center time axis on incident pulse rise (t=0 at threshold crossing).

        Parameters
        ----------
        incident : np.ndarray
            Aligned incident pulse.
        dt : float
            Sampling interval (ms).
        front_thresh : float, default `DEFAULT_FRONT_THRESHOLD` (0.08)
            Fraction of max |incident| used to locate the pulse front.
            A larger value moves t=0 later up the rising edge and a
            smaller one moves it earlier, toward the noise floor.
            Surfaced to the user as ``dyn:hasFrontThreshold`` on the
            wizard's alignment page.

        Returns
        -------
        time_aligned : np.ndarray
            Time vector with t=0 at the pulse front.
        front_idx : int
            Sample index where the pulse front was detected.

        Notes
        -----
        The threshold is crossed many times across a noisy trace, so
        which crossing counts is the whole question.  The search runs
        **backwards from the peak**: starting at ``argmax(|incident|)``
        it walks toward index 0 and stops at the last sample that falls
        below the threshold, returning the sample after it.  ``front_idx``
        is therefore the foot of the rising edge that actually leads to
        the peak.

        Scanning forward from index 0 instead — ``argmax(|inc| > thresh)``
        — returns the *first* crossing anywhere in the trace, so a
        single pre-pulse noise sample above the threshold captures t=0
        and drags it far ahead of the real front.  The lower the
        threshold, the more likely that is, which inverted the
        parameter's meaning: reducing ``front_thresh`` to move t=0
        earlier could instead snap it to unrelated noise.  Because
        strain accumulates from t=0 (see
        :func:`~dynamat.mechanical.shpb.core.stress_strain._integrate_from_origin`),
        an early t=0 let pre-pulse baseline integrate into the strain.

        When no sample before the peak falls below the threshold — a
        pulse already above it at index 0 — ``front_idx`` is 0.
        """
        inc_abs = np.abs(incident)
        if inc_abs.size == 0:
            return np.zeros(0), 0

        peak_idx = int(np.argmax(inc_abs))
        threshold = front_thresh * inc_abs[peak_idx]

        # Walk back from the peak: the last sub-threshold sample before
        # it is the foot of the rising edge, so the front is the next one.
        below = np.flatnonzero(inc_abs[:peak_idx + 1] < threshold)
        front_idx = int(below[-1]) + 1 if below.size else 0

        time_aligned = (np.arange(len(incident)) - front_idx) * dt
        return time_aligned, front_idx
