"""Pulse alignment for SHPB signals.

Role
----
Aligns transmitted and reflected pulses to the incident pulse by
finding integer sample shifts that maximise physical equilibrium
criteria.  The 3-pulse aligner (:meth:`PulseAligner.align`) optimises
two shifts (transmitted + reflected) against a weighted sum of four
physics-informed metrics — Force Balance Coefficient (FBC),
Concordance Correlation Coefficient (CCC), Strain Rate Coefficient
of Variation (SRCV), and Normalised RMSE between the 1-wave and
3-wave force traces.  The elastic 2-pulse variant
(:meth:`PulseAligner.align_elastic`) optimises a single shift
(transmitted) against a shape-similarity blend of NCC + amplitude-
normalised NRMSE — used during bar-on-bar calibration where the
specimen and reflected pulse are absent.

Optimisation runs via SciPy's :func:`differential_evolution` over
caller-bounded shift ranges, evaluated only over the *linear region*
of the incident pulse (its loading ramp: the slice of the leading edge
between the steepest slope's k-linear-fraction crossings, see
:meth:`PulseAligner.scoring_region`).  Restricting to the linear
region focuses the fitness on the ramp where 1-wave / 3-wave
agreement is physically meaningful — the plateau and tail are
excluded.  The search is seeded (``seed``), so a stored seed repeats
it exactly.

Pure signal-processing — no RDF / ontology coupling, no Qt, no I/O.
Stateless beyond the configured wave speed, specimen height,
``k_linear`` fraction, and fitness weights.

Ontology Terms
--------------
None — pure signal-processing utility.  Alignment parameters are
stored on the ``dyn:AlignmentParams`` instance by the wizard's
alignment page (``dyn:hasKLinear``, ``dyn:hasFBCWeight``,
``dyn:hasCCCWeight``, etc.); this module never reads or writes them.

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
from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.optimize import differential_evolution

logger = logging.getLogger(__name__)


# Differential-evolution config shared by the 3-pulse and elastic
# 2-pulse aligners.  Centralised here so future tuning changes one
# place — both align() and align_elastic() forward to these values.
_DE_STRATEGY: str = "best2bin"
_DE_POPSIZE: int = 50
_DE_MAXITER: int = 250
_DE_TOL: float = 5e-5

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

    Optimises integer sample shifts to maximise physical equilibrium
    between 1-wave and 3-wave analysis methods using four physics-
    informed metrics:

    - FBC   : Force Balance Coefficient (front vs back force)
    - CCC   : Lin's Concordance Correlation Coefficient (incident vs
      transmitted - reflected)
    - SRCV  : Strain Rate Coefficient of Variation
      (std(reflected) / mean(|reflected|), inverted via 1/(1+x))
    - NRMSE : Normalised RMSE between incident and (transmitted -
      reflected), inverted via 1/(1+x)

    Optimisation uses :func:`scipy.optimize.differential_evolution`
    over caller-supplied integer-shift bounds, evaluated only over
    the incident pulse's *linear region* (the loading ramp bounded by
    the steepest slope's ``k_linear`` fraction crossings, found on the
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
        Fitness component weights — keys ``'fbc'``, ``'ccc'``,
        ``'srcv'``, ``'nrmse'``, and optionally ``'ramp'`` and
        ``'linearity'`` (the operator's criterion, see Notes; absent
        means 0).  Defaults to
        ``{'fbc': 0.35, 'ccc': 0.25, 'srcv': 0.25, 'nrmse': 0.15}``.
        A ``logger.warning`` is emitted at construction if the
        weights do not sum to 1.0 (within atol 0.01).
    front_threshold : float, default DEFAULT_FRONT_THRESHOLD (0.08)
        Fraction of peak |incident| that places t = 0 for the
        ``'linearity'`` term (:meth:`compute_aligned_time`).  Unused
        while that term's weight is 0.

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

    Notes
    -----
    **The operator's criterion as two optional terms.**  Aligning by
    hand, the operator (1) matches the rising linear portions of the
    incident and of (transmitted - reflected) on the equilibrium figure,
    then (2) nudges the shifts until the stress-strain curve starts with
    a near-straight portion after t = 0.  ``'ramp'`` scores (1): the
    correlation of the smoothed slopes of the two traces over the
    incident's leading edge (:meth:`_ramp_match`).  ``'linearity'``
    scores (2): R^2 of a straight line through 1-wave stress against
    1-wave strain from t = 0 to half the peak stress
    (:meth:`_initial_linearity`).  Both weight 0 by default, which
    leaves the fitness, and every alignment, exactly as before; the
    ontology declares them (``dyn:hasRampMatchWeight``,
    ``dyn:hasInitialLinearityWeight``) like the other four.
    :meth:`propose_front_threshold` is the third part of the criterion:
    a t = 0 threshold from the measured rise time.

    See Also
    --------
    PulseAligner.align : Three-pulse aligner (specimen tests).
    PulseAligner.align_elastic : Two-pulse aligner (bar-on-bar
        calibration; no specimen, no reflected pulse).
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
    ):
        self.bar_wave_speed = bar_wave_speed
        self.specimen_height = specimen_height
        self.k_linear = k_linear
        self.front_threshold = front_threshold
        self.weights = weights or {
            'fbc': 0.35,
            'ccc': 0.25,
            'srcv': 0.25,
            'nrmse': 0.15
        }
        # (incident key, ramp-match window, t = 0 index), cached per incident
        self._incident_context: tuple[tuple, tuple[int, int], int] | None = None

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

        Combines four physics-informed metrics with user-defined weights:
        - FBC and CCC are already in [0, 1] (CCC clipped to max(0, ccc))
        - SRCV and NRMSE are converted via 1/(1+x) similarity transform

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
        shift_t, shift_r = shifts
        T = self._shift_signal(trs, shift_t)
        R = self._shift_signal(ref, shift_r)

        # Calculate physics-informed metrics
        fbc = self._force_balance_coefficient(inc, T, R, idx)
        ccc = self._concordance_correlation(inc, T, R, idx)
        srcv = self._strain_rate_cv(R, idx)
        nrmse = self._normalized_rmse(inc, T, R, idx)

        # Convert to similarities in [0, 1]
        sim_ccc = max(0.0, ccc)
        sim_srcv = 1.0 / (1.0 + srcv)
        sim_nrmse = 1.0 / (1.0 + nrmse)

        # Weighted sum
        fitness = (
            self.weights['fbc'] * fbc +
            self.weights['ccc'] * sim_ccc +
            self.weights['srcv'] * sim_srcv +
            self.weights['nrmse'] * sim_nrmse
        )

        # The operator's criterion (weight 0 by default: not computed).
        w_ramp = self.weights.get('ramp', 0.0)
        w_lin = self.weights.get('linearity', 0.0)
        if w_ramp or w_lin:
            window, t0 = self._context_for(inc)
            if w_ramp:
                fitness += w_ramp * self._ramp_match(inc, T - R, window)
            if w_lin:
                fitness += w_lin * self._initial_linearity(T, R, t0)

        return -fitness if not np.isnan(fitness) else 1e3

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
            ``linearity`` (CCC clipped at 0, SRCV and NRMSE through
            ``1 / (1 + x)``) and ``fitness`` (the weighted sum).
        """
        if idx is None:
            idx = self._find_linear_region(incident, self.k_linear)
        T = self._shift_signal(transmitted, shift_t)
        R = self._shift_signal(reflected, shift_r)
        window, t0 = self._context_for(incident)
        terms = {
            'fbc': self._force_balance_coefficient(incident, T, R, idx),
            'ccc': max(0.0, self._concordance_correlation(incident, T, R, idx)),
            'srcv': 1.0 / (1.0 + self._strain_rate_cv(R, idx)),
            'nrmse': 1.0 / (1.0 + self._normalized_rmse(incident, T, R, idx)),
            'ramp': self._ramp_match(incident, T - R, window),
            'linearity': self._initial_linearity(T, R, t0),
        }
        terms['fitness'] = float(sum(self.weights.get(k, 0.0) * v for k, v in terms.items()))
        return terms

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
            (``dyn:hasAlignmentSeed``).  The same seed on the same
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
        bounds = [search_bounds_t, search_bounds_r]
        result = differential_evolution(
            self._fitness_function,
            bounds,
            args=(incident, transmitted, reflected, idx_linear, time_vector),
            strategy=_DE_STRATEGY,
            popsize=_DE_POPSIZE,
            maxiter=_DE_MAXITER,
            tol=_DE_TOL,
            polish=True,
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
        ``dyn:AlignmentParams`` as ``hasTransmittedShiftValue`` /
        ``hasReflectedShiftValue``), re-apply them deterministically.  This is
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

        Combines NCC and NRMSE with equal weights.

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
        (shift_t,) = shifts
        T = self._shift_signal(trs, shift_t)

        ncc = self._elastic_ncc(inc, T, idx)
        nrmse = self._elastic_nrmse(inc, T, idx)

        sim_ncc = max(0.0, ncc)
        sim_nrmse = 1.0 / (1.0 + nrmse)

        fitness = 0.5 * sim_ncc + 0.5 * sim_nrmse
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
        bounds = [search_bounds_t]
        result = differential_evolution(
            self._elastic_fitness,
            bounds,
            args=(incident, transmitted, idx_linear),
            strategy=_DE_STRATEGY,
            popsize=_DE_POPSIZE,
            maxiter=_DE_MAXITER,
            tol=_DE_TOL,
            polish=True,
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
