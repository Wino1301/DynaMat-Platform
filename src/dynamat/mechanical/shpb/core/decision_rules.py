"""
Headless SHPB decision rules (v2): windows, segment length, shifts, t = 0, evidence and asks.

Role
----
The decisions an operator makes on the SHPB wizard's pages, as
deterministic functions that record what they used.  Each public
function returns a frozen result carrying the **decision**, the
**evidence** it rests on and the **asks**: the conditions under which
the rule stops and an operator must answer (give the value by hand, or
explicitly accept the evidence).  Nothing here gates a save; the
acceptance checks (:mod:`dynamat.mechanical.shpb.checks`) and the
headless service (:mod:`dynamat.services.shpb_tests`) turn the asks
into gates.

**Status (2026-10-15).**  The platform's one alignment method is the
seeded differential evolution of
:class:`~dynamat.mechanical.shpb.core.pulse_alignment.PulseAligner`;
the estimators here are terms of its fitness (:func:`t_estimate` is the
target of its ``'toe'`` term, :class:`EquilibriumTiming` its
``'timing'`` term), a source of its search bounds (:func:`align_v2`'s
pair centres the ``"toe"`` box,
:func:`~dynamat.mechanical.shpb.pipeline.toe_search_bounds`) and
checks (S, U, E: checks 7 and 8 of
:mod:`~dynamat.mechanical.shpb.checks`; :func:`anchored_windows`: check
10), not a second aligner.  :func:`choose_windows` (as the detector),
:func:`pick_front_threshold` and the session-mode rules are **not
wired**: detection stays :class:`PulseDetector`, the front threshold the
operator's per-test choice.

The rules and every constant were validated read-only on 95
operator-revised analyses (22 SS316 of the ``JCPINN_SS316_001``
calibration manifest, 26 A356, 47 SS316A356 0001-0050; 2026-10-14,
code at ``992f01ac``).  Every constant is a **weak recommendation**:
a starting point, the range it was validated over (in its comment)
and the rule for leaving it.  Sample counts are at the lab's 12.5 ns
sampling interval; another rate needs re-validation.

Decisions
---------
1. **Windows** (:func:`choose_windows`): pulse-anchored matched-filter
   maxima (:func:`anchored_windows`), with the fallback ladder
   anchored with geometry -> anchored without geometry -> the wizard's
   :class:`~dynamat.mechanical.shpb.core.pulse_windows.PulseDetector`
   with permissive k-trials -> ask for windows.
2. **Segment length** (:func:`choose_segment_points`): 25000 points,
   raised along 35000 -> 40000 while a main lobe sits within 500
   samples of a segment edge with no energy dropped.
3. **Shifts** (:func:`align_v2`): T = the median of three edge
   estimators in absolute strain; R = least squares in *time* of
   T + R's crossings of I's levels, cross-checked against the
   amplitude least squares (retried from the onset guess when they
   disagree).  The estimator spread and the R disagreement are its
   evidence (:func:`spread_verdict`).
4. **t = 0** (:func:`pick_front_threshold`): the modal threshold of
   the operator's prior analyses in the same session, else
   :data:`DEFAULT_FRONT_THRESHOLD` and an ask.
5. **Session consistency** (:func:`session_deviation`,
   :func:`session_deviations`, :func:`session_wave_speed_flag`,
   :func:`session_gauge_distance_flag`): raw lags against the
   session's leave-one-out median; the session's wave speed and implied
   transmitted gauge distance against the catalog (data flags).

Conventions
-----------
* Segments are the pipeline's (``PulseDetector.segment``), converted to
  strain with each gauge's volts-to-strain factor and to the **positive
  convention** ``I = -incident``, ``T = -transmitted``,
  ``R = +reflected``, so ``I = T + R`` at equilibrium
  (:func:`to_positive_strain`).
* A shift ``s`` moves a pulse right by ``s`` samples, zero-filled
  (:meth:`PulseAligner._shift_signal`).
* A shift pair belongs to its segments.  The window-independent
  quantity is the **raw lag** ``L_x = raw_start_x - raw_start_incident
  - shift_x`` (:func:`raw_lags`, :func:`shifts_from_raw_lags`);
  analyses on different segmentations are compared with it.
* Ask keys are stable strings: ``"windows"``, ``"4"`` (striker),
  ``"S"`` (estimators), ``"E"`` (equilibrium timing),
  ``"front_threshold"``, ``"G"`` (session), ``"D2"`` / ``"D3"`` (data
  flags), ``"bounds"`` (the seeded ensemble's pass 1 on a bound,
  :meth:`~dynamat.mechanical.shpb.core.pulse_alignment.PulseAligner.align_ensemble`).
  The checks reuse them as their IDs.

Ontology Terms
--------------
None read or written here: inputs are arrays and plain numbers.  The
callers store the decisions on ``dyn:PulseDetectionParams``
(``dyn:hasStartIndex`` / ``dyn:hasEndIndex``, ``dyn:hasPulsePoints``,
``dyn:hasDetectionLowerBound`` / ``dyn:hasDetectionUpperBound``),
``dyn:SegmentationParams`` (``dyn:hasSegmentPoints``) and
the test (``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``) and
``dyn:AlignmentParams`` (``dyn:hasFrontThreshold``).

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` -- the detector of
  ladder rung 3, the segments
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- the zero-filled
  shift, :data:`DEFAULT_FRONT_THRESHOLD`
- :mod:`dynamat.mechanical.shpb.core.stress_strain` --
  ``gauge_conversion_factor``, the volts-to-strain factor of
  :func:`to_positive_strain`
- :mod:`dynamat.mechanical.shpb.checks` -- checks 7 (U / S), 8 (E) and
  10 (anchored windows) use the verdicts and windows here
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from .pulse_alignment import DEFAULT_FRONT_THRESHOLD, PulseAligner
from .pulse_windows import PulseDetector, Segment

Status = Literal["pass", "warn", "fail", "n/a"]

#: Identifies the rule set and its frozen constants; a refinement that
#: changes any decision below gets a new identifier.
RULES_VERSION: str = "v2"

#: The ladder rung that decided the windows (:attr:`DetectionDecision.method`).
WINDOW_METHOD_ANCHORED = "anchored"
WINDOW_METHOD_ANCHORED_NO_GEOMETRY = "anchored-no-geometry"
WINDOW_METHOD_DETECTOR = "detector"

# ---------------------------------------------------------------------------
# Detection (samples)
# ---------------------------------------------------------------------------
# Matched-filter maxima are searched inside these trace bounds (the ontology
# defaults of dyn:hasDetectionLowerBound / dyn:hasDetectionUpperBound).
# Validated: anchored windows select the operator's pulses on 95/95 records.
DETECT_LOWER: int = 10000
DETECT_UPPER: int = 115000
# Correlation maxima kept as candidates: >= 20 % of the largest.
_PEAK_FLOOR: float = 0.2
# A "large" maximum: >= 50 % of the largest (incident = the earliest one).
_BIG: float = 0.5
# Reflected candidates for the geometric pick: >= 30 % of the largest.
_REFLECTED_NEAR_FRAC: float = 0.3
# The reflected maximum lies >= 0.5 pulse lengths after the incident's.
_REFLECTED_AFTER_PP: float = 0.5
# Without geometry: earliest large tensile maximum >= 0.75 pulse lengths after
# the incident (identical windows to the geometric pick on all 95).
_REFLECTED_AFTER_PP_NO_GEOMETRY: float = 0.75
# Baseline of the matched filter: median of the first samples of the trace.
_BASELINE_SAMPLES: int = 2000
# Ladder rung 3: the wizard's detector with permissive thresholds (83/95 right
# pulses; 500,250,100 gave 82/95).  The ontology default 6000,4000,2000 found
# no window on 11/95.
FALLBACK_K_TRIALS: tuple[float, ...] = (1500.0, 1000.0, 500.0)

# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------
# Points per segment, raised in order while a lobe crowds an edge with no
# energy dropped.  A356 2026-04-13/14 (gauges 003/004/005): transmitted 5 %
# lobe 25150-33280 samples; 35000 fixes 7/10 records, 40000 fixes 8/10.  The
# effect of the higher rungs on the processed curves was not re-run end to end.
SEGMENT_POINTS_LADDER: tuple[int, ...] = (25000, 35000, 40000)
# Main lobe (5 % of peak) margin to each segment edge (samples).
LOBE_MARGIN_MIN: int = 500
# Energy fraction of the widened window the centring move may drop.  Operator
# windows dropped up to 6.3 %; anchored windows drop none on the 95.
DROPPED_ENERGY_MAX: float = 0.005
# Main lobe: samples above this fraction of the segment's peak.
_LOBE_FRAC: float = 0.05

# ---------------------------------------------------------------------------
# Alignment, T: median of three edge estimators in absolute strain (the
# operator lays T's foot on I's foot; gain-free shape matching was 2-4x worse,
# 37 % vs 83 % within 200 samples).  Validated: shaper 381/508/635 um, 12 and
# 18 in strikers, T/I 0.33-0.9.
# ---------------------------------------------------------------------------
T_CROSS_LEVEL: float = 0.05          # crossing estimator, fraction of I's peak
T_TOE_TOPS: tuple[float, ...] = (0.10, 0.15)   # toe least squares end at these I levels
T_TOE_PRE: int = 200                 # toe window starts this far before I's 1 % foot
T_GUESS_LEVEL: float = 0.10          # crossing that centres the toe search
SEARCH_HALF_T: int = 3000            # toe search half-width around the centre
# Alignment, R given T: least squares in *time*, T + R crossing these levels of
# I's peak when I does (an amplitude mismatch above the knee cannot pull it;
# the amplitude fit was 761 samples off on SS316A356-0028).
R_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75)
R_HALF: int = 1500                   # timing search half-width around the L2 estimate
R_STEP: int = 5                      # timing grid step, refined to 1 around the best
R_RESCUE_HALF: int = 3000            # retry half-width around the onset guess
# Cross-check: amplitude least squares over [I's 2 % foot - 1000, 95 % level).
R_L2_PRE: int = 1000
R_L2_TOP: float = 0.95
SEARCH_HALF_R: int = 4000            # L2 search half-width around the onset guess
R_RESCUE_DISAGREE: int = 600         # timing vs L2 beyond this: retry timing from the onset guess

# ---------------------------------------------------------------------------
# Evidence bands (the operator's 95 analyses)
# ---------------------------------------------------------------------------
ASK_T_SPREAD: int = 250              # T estimators' spread: operator-set max 209; fired 0/95
ASK_R_DISAGREE: int = 300            # |R timing - R L2|: p95 111; fired once (988, SS316A356-0028)
REVIEW_TIMING_RMS: float = 320.0     # E pass limit, a soft note on the rules' own shifts
LOW_T_OVER_I: float = 0.4            # T's toe weakly determined below this (+/-300 typical)
E_PASS: float = 320.0                # equilibrium timing RMS: operator p95 319
E_WARN: float = 450.0                # operator max 402; above: fail
U_PASS: int = 300                    # |given shift - rules| per axis: operator p95 305
U_WARN: int = 600                    # operator max 504; above: fail
# Session consistency (leave-one-out, >= 3 tests): asks fired on 3/95
# (SS316A356-0003 +1452, -0005 +2515: seating or a gap; A356-0016: geometry).
SESSION_MIN_TESTS: int = 3
ASK_SESSION_T: int = 1000
ASK_SESSION_R: int = 600
REVIEW_SESSION_T: int = 400
REVIEW_SESSION_R: int = 200
# Data flags, session level.  Wave speed band: geometry-good sessions 4771-5179
# m/s; 2025-11-12 reads ~4490 (implies d_inc ~1325 mm, catalog 1219.2).
WAVE_SPEED_MIN: float = 4750.0
WAVE_SPEED_MAX: float = 5200.0
# Implied transmitted gauge distance vs catalog: StrainGauge_SHPB_002 catalog
# 914.4 mm, every session's median implies 1247-1268 mm.
GAUGE_DISTANCE_TOLERANCE: float = 0.05

# ---------------------------------------------------------------------------
# t = 0
# ---------------------------------------------------------------------------
# Operator choices span 0.03-0.12; no signal feature predicts them (rise time
# rho -0.02); the session (date x material) explains 84 % of the variance.
FRONT_THRESHOLD_RANGE: tuple[float, float] = (0.03, 0.12)
# Thresholds equal to this many decimals count as one mode.
_THRESHOLD_DECIMALS: int = 3

#: How each ask is answered (callers map these onto their own arguments).
ANSWERS: dict[str, str] = {
    "windows": "give the pulse windows by hand",
    "4": "confirm the striker in the test conditions, or accept the evidence",
    "S": "give the shift pair by hand, or accept the rules' shifts",
    "E": "give the shift pair by hand, or accept",
    "front_threshold": "give the series' t = 0 threshold (dyn:hasFrontThreshold), or accept the default",
    "G": "confirm the test (seating, gap, gauge geometry) by accepting, or give the shift pair",
    "D2": "confirm the session's incident gauge geometry (catalog) by accepting",
    "D3": "confirm the transmitted gauge distance (catalog) by accepting",
    "bounds": "give the shift search bounds or the shift pair by hand",
}


# ============================================================================
# Results
# ============================================================================

@dataclass(frozen=True)
class Ask:
    """
    A condition under which the rules stop and an operator answers.

    Attributes
    ----------
    key : str
        Stable ID (see the module Conventions); also the check ID and the
        name an explicit acceptance uses.
    message : str
        What was found, with the values.
    answer : str
        How to answer it (:data:`ANSWERS`).
    evidence : dict
        The numbers behind it.
    """

    key: str
    message: str
    answer: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return _jsonable(asdict(self))


def make_ask(key: str, message: str, **evidence: Any) -> Ask:
    """
    An :class:`Ask` with its :data:`ANSWERS` text.

    Parameters
    ----------
    key : str
        Ask key.
    message : str
        What was found.
    **evidence
        The numbers behind it.

    Returns
    -------
    Ask
    """
    return Ask(key, message, ANSWERS.get(key, ""), dict(evidence))


@dataclass(frozen=True)
class Verdict:
    """
    One evidence check's outcome (the core of checks S, U, E and the session checks).

    Attributes
    ----------
    status : {"pass", "warn", "fail", "n/a"}
    value : float or None
        The number judged.
    limits : str
        The bands, for the report.
    detail : str
        What was compared.
    evidence : dict
        The numbers behind it.
    """

    status: Status
    value: float | None
    limits: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionDecision:
    """
    The pulse windows and how they were found.

    Attributes
    ----------
    windows : dict of str to (int, int)
        ``incident`` / ``transmitted`` / ``reflected`` -> ``(start, end)``;
        empty when the ladder found none (then :attr:`asks` holds
        ``"windows"``).
    method : str or None
        The rung that decided: :data:`WINDOW_METHOD_ANCHORED`,
        :data:`WINDOW_METHOD_ANCHORED_NO_GEOMETRY`,
        :data:`WINDOW_METHOD_DETECTOR`, or ``None``.
    parameters : dict
        What the deciding rung read (pulse points, bounds, lags, k-trials).
    evidence : dict
        Per rung tried: windows, matched-filter peaks, why it was left.
    asks : tuple of Ask
    """

    windows: dict[str, tuple[int, int]]
    method: str | None
    parameters: dict[str, Any] = field(default_factory=dict)
    evidence: dict[str, Any] = field(default_factory=dict)
    asks: tuple[Ask, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return _jsonable({"windows": self.windows, "method": self.method, "parameters": self.parameters,
                          "evidence": self.evidence, "asks": [a.to_dict() for a in self.asks]})


@dataclass(frozen=True)
class SegmentPointsDecision:
    """
    Points per segment and the ladder evidence.

    Attributes
    ----------
    segment_points : int
    evidence : dict
        Per rung tried: worst lobe margin, worst dropped energy, per pulse.
    notes : tuple of str
        Soft notes (a long transmitted tail left as a descriptor).
    """

    segment_points: int
    evidence: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        return _jsonable(asdict(self))


@dataclass(frozen=True)
class AlignmentDecision:
    """
    The rules' shift pair and the evidence an operator reads.

    Attributes
    ----------
    shift_t, shift_r : int
        The pair, in samples (segment frame).
    t_candidates : dict of str to int or None
        The three T estimators (``cross0.05``, ``toe0.1``, ``toe0.15``).
    r_l2 : int
        R by amplitude least squares (the cross-check).
    onset_guess : (int, int)
        Ramp-line foot guess, the centre of the R searches.
    rescued : bool
        Timing was retried from the onset guess and kept (timing vs L2
        beyond :data:`R_RESCUE_DISAGREE`).
    timing_rms : float
        Equilibrium timing RMS at the pair (samples; ``inf`` when T + R
        never reaches 0.9 of I's peak).
    spread_t : int
        Max - min of the T estimators.
    r_disagreement : int
        ``|R timing - R L2|``.
    t_over_i : float
        Peak T over peak I (strain).
    search_t, search_r : (int, int)
        The shift ranges the estimators scanned.
    asks : tuple of Ask
        ``"S"`` (spread, disagreement), ``"E"`` (timing undefined).
    review : tuple of str
        Soft notes: timing RMS above the E pass limit, low T/I.
    """

    shift_t: int
    shift_r: int
    t_candidates: dict[str, int | None]
    r_l2: int
    onset_guess: tuple[int, int]
    rescued: bool
    timing_rms: float
    spread_t: int
    r_disagreement: int
    t_over_i: float
    search_t: tuple[int, int]
    search_r: tuple[int, int]
    asks: tuple[Ask, ...] = ()
    review: tuple[str, ...] = ()

    @property
    def shifts(self) -> tuple[int, int]:
        """``(shift_t, shift_r)``."""
        return self.shift_t, self.shift_r

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        out = asdict(self)
        out["asks"] = [a.to_dict() for a in self.asks]
        out["rules"] = RULES_VERSION
        return _jsonable(out)


@dataclass(frozen=True)
class FrontThresholdDecision:
    """
    The t = 0 threshold and which rule picked it.

    Attributes
    ----------
    value : float
    rule : str
        ``"session mode of N"``, ``"default (no session analyses)"`` or
        ``"given"``.
    session_values : tuple of float
        The session's stored thresholds the mode was taken over.
    asks : tuple of Ask
        ``"front_threshold"`` when the default was used.
    review : tuple of str
        A given value outside :data:`FRONT_THRESHOLD_RANGE`.
    """

    value: float
    rule: str
    session_values: tuple[float, ...] = ()
    asks: tuple[Ask, ...] = ()
    review: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        out = asdict(self)
        out["asks"] = [a.to_dict() for a in self.asks]
        return _jsonable(out)


@dataclass(frozen=True)
class SessionDecision:
    """
    One test's raw lags against its session (leave-one-out).

    Attributes
    ----------
    deviation : (float, float) or None
        ``(L_T - median, L_R - median)`` over the other tests; ``None``
        with fewer than :data:`SESSION_MIN_TESTS` tests in the session.
    median : (float, float) or None
    n_peers : int
        Other tests in the session.
    asks : tuple of Ask
        ``"G"`` beyond the ask limits.
    review : tuple of str
        Beyond the review limits.
    """

    deviation: tuple[float, float] | None
    median: tuple[float, float] | None
    n_peers: int
    asks: tuple[Ask, ...] = ()
    review: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        out = asdict(self)
        out["asks"] = [a.to_dict() for a in self.asks]
        return _jsonable(out)


def _jsonable(value: Any) -> Any:
    """Plain Python types (numpy scalars, tuples, ``inf`` as a string) for JSON."""
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else str(number)
    return value


# ============================================================================
# Conventions: strain, raw lags, pulse length
# ============================================================================

def to_positive_strain(
    incident: np.ndarray, transmitted: np.ndarray, reflected: np.ndarray,
    incident_factor: float, transmitted_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Segments (volts) -> ``(I, T, R)`` in strain, compressive positive.

    Parameters
    ----------
    incident, transmitted, reflected : np.ndarray
        Segmented pulses in volts (the reflected pulse rides the incident gauge).
    incident_factor, transmitted_factor : float
        Volts-to-strain factors of the incident and transmission gauges
        (:func:`~dynamat.mechanical.shpb.core.stress_strain.gauge_conversion_factor`).

    Returns
    -------
    tuple of np.ndarray
        ``(-incident * k_i, -transmitted * k_t, reflected * k_i)``.
    """
    return (-np.asarray(incident, float) * incident_factor,
            -np.asarray(transmitted, float) * transmitted_factor,
            np.asarray(reflected, float) * incident_factor)


def raw_lags(raw_starts: Mapping[str, int], shift_t: int, shift_r: int) -> tuple[int, int]:
    """
    Window-independent raw lags ``(L_T, L_R)`` of a shift pair on its segments.

    Parameters
    ----------
    raw_starts : mapping of str to int
        ``Segment.raw_start`` per pulse.
    shift_t, shift_r : int
        The shift pair in that segmentation's frame.

    Returns
    -------
    tuple of (int, int)
    """
    i = int(raw_starts["incident"])
    return (int(raw_starts["transmitted"]) - i - int(shift_t),
            int(raw_starts["reflected"]) - i - int(shift_r))


def shifts_from_raw_lags(raw_starts: Mapping[str, int], lag_t: int, lag_r: int) -> tuple[int, int]:
    """
    The shift pair reproducing raw lags ``(L_T, L_R)`` on another segmentation.

    Parameters
    ----------
    raw_starts : mapping of str to int
        ``Segment.raw_start`` per pulse of the target segmentation.
    lag_t, lag_r : int
        Raw lags (:func:`raw_lags` of the source analysis).

    Returns
    -------
    tuple of (int, int)
    """
    i = int(raw_starts["incident"])
    return (int(raw_starts["transmitted"]) - i - int(lag_t),
            int(raw_starts["reflected"]) - i - int(lag_r))


def striker_pulse_points(striker_length: float, striker_wave_speed: float, sampling_interval: float) -> int:
    """
    Expected pulse length ``2 L / c`` of the **logged** striker, in samples.

    Parameters
    ----------
    striker_length : float
        m.
    striker_wave_speed : float
        m/s (catalog).
    sampling_interval : float
        Seconds per sample.

    Returns
    -------
    int
        9846 for the 12 in C350 striker, 14768 for the 18 in, at 12.5 ns.
    """
    return int(round(2.0 * striker_length / striker_wave_speed / sampling_interval))


# ============================================================================
# Signal helpers (the validated experiment's, unchanged)
# ============================================================================

def _shift(x: np.ndarray, s: int) -> np.ndarray:
    return PulseAligner._shift_signal(np.asarray(x, dtype=float), int(round(s)))


def _cross(x: np.ndarray, level: float, anchor: int) -> float:
    """Fractional index where *x* last rises through *level* before *anchor* (``nan`` if never below)."""
    below = np.flatnonzero(x[:anchor + 1] < level)
    if not below.size:
        return np.nan
    i = int(below[-1])
    if i + 1 >= len(x):
        return float(i)
    d = x[i + 1] - x[i]
    return i + (level - x[i]) / d if d else float(i)


def _edge(x: np.ndarray, top: float = 0.9) -> tuple[float, int]:
    """``(peak, first index >= top * peak)``."""
    pk = float(np.max(x))
    return pk, int(np.flatnonzero(x >= top * pk)[0])


def _foot(x: np.ndarray, f: float) -> float:
    pk, hi = _edge(x)
    return _cross(x, f * pk, hi)


def _level_idx(x: np.ndarray, f: float, top: float = 0.9) -> int:
    pk, hi = _edge(x, top)
    if f >= top:
        k = np.flatnonzero(x >= f * pk)
        return int(k[0]) if k.size else hi
    c = _cross(x, f * pk, hi)
    return int(np.ceil(c)) if np.isfinite(c) else 0


def _l2_scan(x: np.ndarray, y: np.ndarray, w0: int, w1: int, shifts: np.ndarray) -> np.ndarray:
    """``mean_{k in [w0, w1)} (x[k - s] - y[k])^2`` for every shift *s* (FFT)."""
    shifts = np.asarray(shifts, int)
    yw = np.asarray(y[w0:w1], float)
    m = len(yw)
    pad = int(np.abs(shifts).max() + m + 1)
    xp = np.concatenate((np.zeros(pad), np.asarray(x, float), np.zeros(pad)))
    corr = fftconvolve(xp, yw[::-1], mode="valid")
    c2 = np.concatenate(([0.0], np.cumsum(xp ** 2)))
    u = w0 - shifts + pad
    return (c2[u + m] - c2[u] - 2 * corr[u] + float(np.sum(yw ** 2))) / m


# ============================================================================
# 1. Windows
# ============================================================================

def _half_sine(n: int, polarity: str) -> np.ndarray:
    t = np.sin(np.pi * np.arange(n) / max(n - 1, 1))
    t /= np.sqrt(np.sum(t ** 2))
    return -t if polarity == "compressive" else t


def _corr_peaks(sig: np.ndarray, pp: int, polarity: str, lower: int, upper: int) -> tuple[np.ndarray, np.ndarray]:
    sig = np.asarray(sig, float)
    sig = sig - np.median(sig[:_BASELINE_SAMPLES])
    c = fftconvolve(sig, _half_sine(pp, polarity)[::-1], mode="same")
    lo, hi = max(0, lower + pp // 2), min(len(c), upper - pp // 2)
    if hi <= lo:
        lo, hi = 0, len(c)
    seg = c[lo:hi]
    pk, pr = find_peaks(seg, height=_PEAK_FLOOR * float(np.max(seg)), distance=max(1, pp // 2))
    return pk + lo, pr["peak_heights"]


def _first_big(pk: np.ndarray, h: np.ndarray, after: float | None = None) -> int | None:
    if after is not None:
        keep = pk > after
        pk, h = pk[keep], h[keep]
    if not pk.size:
        return None
    return int(pk[np.flatnonzero(h >= _BIG * h.max())[0]])


def anchored_windows(
    incident_bar: np.ndarray,
    transmission_bar: np.ndarray,
    pulse_points: int,
    lag_incident: float | None = None,
    lag_reflected: float | None = None,
    lower: int = DETECT_LOWER,
    upper: int = DETECT_UPPER,
) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    """
    Pulse-anchored windows: matched-filter maxima +/- ``pulse_points / 2``.

    Incident: the earliest compressive maximum >= 50 % of the largest.
    Transmitted: the earliest large compressive maximum on the
    transmission bar after incident + *lag_incident* (only the incident
    gauge distance is used, so a wrong transmitted gauge distance cannot
    move it).  Reflected: the tensile maximum nearest incident +
    *lag_reflected* when it is known, else the earliest large tensile
    maximum after incident + 0.75 pulse lengths.

    Parameters
    ----------
    incident_bar, transmission_bar : np.ndarray
        Raw channels (volts).
    pulse_points : int
        ``2 L_striker / c_striker`` of the logged striker
        (:func:`striker_pulse_points`).
    lag_incident : float or None, optional
        ``d_incident_gauge / c_incident_bar`` in samples.
    lag_reflected : float or None, optional
        ``2 d_incident_gauge / c_incident_bar`` in samples.
    lower, upper : int, optional
        Trace bounds of the search.

    Returns
    -------
    windows : dict of str to (int, int)
        The pulses found (a pulse with no maximum is left out).
    evidence : dict
        Peak indices, the count of large incident maxima, the
        incident-relative lags of the picks.
    """
    pki, hi = _corr_peaks(incident_bar, pulse_points, "compressive", lower, upper)
    pkr, hr = _corr_peaks(incident_bar, pulse_points, "tensile", lower, upper)
    pkt, ht = _corr_peaks(transmission_bar, pulse_points, "compressive", lower, upper)
    i = _first_big(pki, hi)
    if i is None:
        return {}, {"incident_peak": None}
    t = _first_big(pkt, ht, after=i + (lag_incident or 0))
    r = None
    if lag_reflected:
        keep = pkr > i + _REFLECTED_AFTER_PP * pulse_points
        cand, hh = pkr[keep], hr[keep]
        if cand.size:
            big = np.flatnonzero(hh >= _REFLECTED_NEAR_FRAC * hh.max())
            r = int(cand[big[np.argmin(np.abs(cand[big] - (i + lag_reflected)))]])
    else:
        r = _first_big(pkr, hr, after=i + _REFLECTED_AFTER_PP_NO_GEOMETRY * pulse_points)
    half = pulse_points // 2
    n = min(len(incident_bar), len(transmission_bar))
    windows = {name: (max(0, c - half), min(n, c + half)) for name, c in
               (("incident", i), ("transmitted", t), ("reflected", r)) if c is not None}
    evidence = {
        "incident_peak": i, "transmitted_peak": t, "reflected_peak": r,
        "large_incident_maxima": int(np.sum(hi >= _BIG * hi.max())),
        "t_minus_i": None if t is None else t - i,
        "r_minus_i": None if r is None else r - i,
    }
    return windows, evidence


def _order_problems(
    windows: Mapping[str, tuple[int, int]], pulse_points: int, lag_incident: float | None,
) -> list[str]:
    """Missing pulses, or an arrival order no SHPB shot produces."""
    problems = [f"no {p} pulse" for p in ("incident", "transmitted", "reflected") if p not in windows]
    if problems:
        return problems
    centre = {p: (s + e) / 2 for p, (s, e) in windows.items()}
    if centre["transmitted"] <= centre["incident"] + (lag_incident or 0):
        problems.append("transmitted pulse does not follow the incident")
    if centre["reflected"] <= centre["incident"] + _REFLECTED_AFTER_PP * pulse_points:
        problems.append("reflected pulse does not follow the incident")
    return problems


def choose_windows(
    incident_bar: np.ndarray,
    transmission_bar: np.ndarray,
    pulse_points: int,
    *,
    lag_incident: float | None = None,
    lag_reflected: float | None = None,
    lower: int = DETECT_LOWER,
    upper: int = DETECT_UPPER,
    min_separation: int | None = None,
) -> DetectionDecision:
    """
    The three windows of a specimen test, down the fallback ladder.

    Rungs, in order (the first that finds every pulse in a possible
    order decides): (1) :func:`anchored_windows` with the geometry
    lags; (2) without them; (3) the wizard's :class:`PulseDetector`
    with ``pulse_points`` and :data:`FALLBACK_K_TRIALS`; (4) ask for
    windows.  Validated: rung 1 decides on 95/95.  The wave speed and
    the duration ratio are checks of the result (2 and 4), not rung
    criteria: off on one test they flag a wrong window, off on a whole
    session they flag metadata.

    Parameters
    ----------
    incident_bar, transmission_bar : np.ndarray
        Raw channels (volts).
    pulse_points : int
        ``2 L / c`` of the logged striker (:func:`striker_pulse_points`).
    lag_incident, lag_reflected : float or None, optional
        ``d_inc / c`` and ``2 d_inc / c`` in samples; ``None`` skips rung 1.
    lower, upper : int, optional
        Trace bounds (``dyn:hasDetectionLowerBound`` / ``dyn:hasDetectionUpperBound``).
    min_separation : int or None, optional
        ``dyn:hasMinSeparation`` for rung 3.

    Returns
    -------
    DetectionDecision
    """
    tried: list[dict[str, Any]] = []
    rungs = []
    if lag_incident is not None and lag_reflected is not None:
        rungs.append((WINDOW_METHOD_ANCHORED, lag_incident, lag_reflected))
    rungs.append((WINDOW_METHOD_ANCHORED_NO_GEOMETRY, None, None))
    for method, lag_i, lag_r in rungs:
        windows, evidence = anchored_windows(incident_bar, transmission_bar, pulse_points,
                                             lag_i, lag_r, lower, upper)
        problems = _order_problems(windows, pulse_points, lag_i)
        tried.append({"method": method, "windows": windows, "problems": problems, **evidence})
        if not problems:
            parameters = {"pulse_points": int(pulse_points), "lower": int(lower), "upper": int(upper),
                          "lag_incident": lag_i, "lag_reflected": lag_r}
            return DetectionDecision(windows, method, parameters, {"rungs": tried})

    signals = {"incident": incident_bar, "transmitted": transmission_bar, "reflected": incident_bar}
    windows = {}
    notes = []
    for pulse, signal in signals.items():
        polarity = "tensile" if pulse == "reflected" else "compressive"
        try:
            found = PulseDetector(int(pulse_points), FALLBACK_K_TRIALS, polarity,
                                  min_separation).find_window(np.asarray(signal, float), lower, upper, "median")
            windows[pulse] = (int(found[0]), int(found[1]))
        except (RuntimeError, ValueError) as exc:     # no candidate: the rung fails, the ladder goes on
            notes.append(f"{pulse}: {exc}")
    problems = _order_problems(windows, pulse_points, lag_incident) + notes
    tried.append({"method": WINDOW_METHOD_DETECTOR, "windows": windows, "problems": problems,
                  "k_trials": list(FALLBACK_K_TRIALS)})
    if not problems:
        parameters = {"pulse_points": int(pulse_points), "lower": int(lower), "upper": int(upper),
                      "k_trials": list(FALLBACK_K_TRIALS), "min_separation": min_separation}
        return DetectionDecision(windows, WINDOW_METHOD_DETECTOR, parameters, {"rungs": tried})
    return DetectionDecision({}, None, {"pulse_points": int(pulse_points)}, {"rungs": tried}, (
        make_ask("windows", "no detection rung found three pulses in order: "
                 + "; ".join(f"{t['method']}: {', '.join(t['problems'])}" for t in tried)),))


# ============================================================================
# 2. Segment length
# ============================================================================

def lobe_bounds(data: np.ndarray, frac: float = _LOBE_FRAC) -> tuple[int, int]:
    """
    ``[front, back)`` of a segment's main lobe: above *frac* of its peak around it.

    Parameters
    ----------
    data : np.ndarray
        A segment.
    frac : float, optional
        Fraction of ``max |data|``.

    Returns
    -------
    tuple of (int, int)
    """
    x = np.abs(np.asarray(data, dtype=float))
    if x.size == 0 or not np.any(x > 0):
        return 0, len(x)
    peak = int(np.argmax(x))
    below = np.flatnonzero(x[:peak + 1] < frac * x[peak])
    front = int(below[-1]) + 1 if below.size else 0
    after = np.flatnonzero(x[peak:] < frac * x[peak])
    back = peak + int(after[0]) if after.size else len(x)
    return front, back


def dropped_energy(signal: np.ndarray, segment: Segment, n_points: int) -> float:
    """
    Energy fraction of the widened window that the centring move dropped.

    Parameters
    ----------
    signal : np.ndarray
        The raw channel the segment was cut from.
    segment : Segment
        :meth:`PulseDetector.segment` output.
    n_points : int
        Its length.

    Returns
    -------
    float
    """
    signal = np.asarray(signal, dtype=float)
    start = segment.context_start
    context = np.zeros(n_points)
    hi = min(start + n_points, len(signal))
    if hi > start:
        context[:hi - start] = signal[start:hi]
    total = float(np.sum(context ** 2))
    if total == 0 or segment.centering_shift == 0:
        return 0.0
    shift = segment.centering_shift
    dropped = context[n_points - shift:] if shift > 0 else context[:-shift]
    return float(np.sum(dropped ** 2) / total)


def containment(signal: np.ndarray, segment: Segment, n_points: int) -> tuple[int, float]:
    """
    ``(lobe margin to the nearer segment edge, dropped energy)`` of one segment.

    Parameters
    ----------
    signal : np.ndarray
        The raw channel.
    segment : Segment
    n_points : int

    Returns
    -------
    tuple of (int, float)
    """
    front, back = lobe_bounds(segment.data)
    return int(min(front, len(segment.data) - back)), dropped_energy(signal, segment, n_points)


def choose_segment_points(
    measure: Callable[[int], Mapping[str, tuple[int, float]]],
    ladder: Sequence[int] = SEGMENT_POINTS_LADDER,
) -> SegmentPointsDecision:
    """
    Points per segment: the first rung whose lobes all clear the edges.

    Climbs *ladder* while the worst lobe margin is under
    :data:`LOBE_MARGIN_MIN` with no energy dropped.  Energy dropped
    (>= :data:`DROPPED_ENERGY_MAX`) is a window problem the length does
    not fix: the climb stops (check 5 gates it), and a rung that starts
    dropping energy is not taken.  A lobe still crowding an edge on the
    last rung is a descriptor (a long transmitted tail), not an ask.

    Parameters
    ----------
    measure : callable
        ``n_points -> {pulse: (margin, dropped)}``: segments every pulse
        at that length (:func:`containment`).
    ladder : sequence of int, optional
        Increasing lengths.

    Returns
    -------
    SegmentPointsDecision
    """
    rungs = []
    chosen = int(ladder[0])
    notes: list[str] = []
    for k, n in enumerate(ladder):
        per_pulse = {p: (int(m), float(d)) for p, (m, d) in measure(int(n)).items()}
        margin = min(m for m, _ in per_pulse.values())
        dropped = max(d for _, d in per_pulse.values())
        rungs.append({"segment_points": int(n), "worst_margin": margin, "worst_dropped": dropped,
                      "per_pulse": per_pulse})
        if dropped >= DROPPED_ENERGY_MAX:
            if k:
                notes.append(f"{n} points drop {dropped:.2%} of a window's energy: kept {chosen}")
            break
        chosen = int(n)
        if margin >= LOBE_MARGIN_MIN:
            break
    else:
        notes.append(f"a lobe stays {rungs[-1]['worst_margin']} samples from a segment edge at "
                     f"{chosen} points (a long transmitted tail): a descriptor, not an ask")
    return SegmentPointsDecision(chosen, {"rungs": rungs, "ladder": [int(n) for n in ladder]}, tuple(notes))


# ============================================================================
# 3. Shifts
# ============================================================================

def _line_foot(x: np.ndarray, lo: float = 0.1, hi_f: float = 0.6, peak: float | None = None) -> float:
    pk = np.max(x) if peak is None else peak
    h = np.flatnonzero(x >= hi_f * pk)
    if not h.size:
        return np.nan
    h = int(h[0])
    below = np.flatnonzero(x[:h + 1] < lo * pk)
    lo_i = int(below[-1]) + 1 if below.size else 0
    if h - lo_i < 5:
        return np.nan
    p = np.polyfit(np.arange(lo_i, h + 1), x[lo_i:h + 1], 1)
    return -p[1] / p[0] if p[0] > 0 else np.nan


def onset_guess(I: np.ndarray, T: np.ndarray, R: np.ndarray) -> tuple[int, int]:
    """
    ``(T, R)`` shifts putting each pulse's 10-60 % ramp-line foot on the incident's.

    Parameters
    ----------
    I, T, R : np.ndarray
        Positive-convention strain segments (:func:`to_positive_strain`).

    Returns
    -------
    tuple of (int, int)
        ``0`` for a pulse whose foot cannot be fitted.
    """
    fi = _line_foot(I)
    fr = _line_foot(R)
    return (_t_onset_guess(I, T),
            int(round(fi - fr)) if np.isfinite(fi - fr) else 0)


def _t_onset_guess(I: np.ndarray, T: np.ndarray) -> int:
    """The T half of :func:`onset_guess` (it reads only I and T)."""
    fi = _line_foot(I)
    t_hi = np.flatnonzero(T >= 0.3 * np.max(T))
    t_start = int(t_hi[0]) if t_hi.size else 0
    _, hi = _edge(I)
    rise = max(1, hi - int(fi if np.isfinite(fi) else 0))
    ft = _line_foot(T, peak=np.max(T[: t_start + 3 * rise]))
    return int(round(fi - ft)) if np.isfinite(fi - ft) else 0


def t_by_crossing(I: np.ndarray, T: np.ndarray, level: float) -> int | None:
    """
    T shift making T cross ``level * peak(I)`` when I does (absolute strain).

    Parameters
    ----------
    I, T : np.ndarray
        Positive-convention strain segments.
    level : float
        Fraction of I's peak.

    Returns
    -------
    int or None
        ``None`` when T never reaches the level.
    """
    pk, _ = _edge(I)
    s0 = max(0, int(_foot(I, 0.01)) - 10)
    k = np.flatnonzero(I[s0:] >= level * pk)
    kt = np.flatnonzero(T >= level * pk)
    if not k.size or not kt.size:
        return None

    def sub(x, i):
        return i - 1 + (level * pk - x[i - 1]) / (x[i] - x[i - 1]) if i > 0 and x[i] != x[i - 1] else float(i)
    return int(round(sub(I, s0 + int(k[0])) - sub(T, int(kt[0]))))


def t_by_toe(I: np.ndarray, T: np.ndarray, top: float, center: int,
             pre: int = T_TOE_PRE, half: int = SEARCH_HALF_T) -> int:
    """
    T shift by least squares of T against I over I's toe, ``[1 % foot - pre, top]``.

    Parameters
    ----------
    I, T : np.ndarray
        Positive-convention strain segments.
    top : float
        Fraction of I's peak where the window ends.
    center : int
        Centre of the scanned shifts.
    pre, half : int, optional
        Window start before the foot; scan half-width.

    Returns
    -------
    int
    """
    w0 = max(0, int(_foot(I, 0.01)) - pre)
    w1 = _level_idx(I, top) + 1
    s = np.arange(center - half, center + half + 1)
    return int(s[np.argmin(_l2_scan(T, I, w0, w1, s))])


def t_estimate(I: np.ndarray, T: np.ndarray) -> tuple[int, dict[str, int | None]]:
    """
    T's toe on I's toe: the median of the three edge estimators (absolute strain).

    :func:`t_by_crossing` at :data:`T_CROSS_LEVEL` and :func:`t_by_toe`
    at each of :data:`T_TOE_TOPS`, the toe searches centred on the
    :data:`T_GUESS_LEVEL` crossing (else the ramp-line foot guess).  The
    T half of :func:`align_v2`, and the target of the seeded search's
    ``'toe'`` term
    (:class:`~dynamat.mechanical.shpb.core.pulse_alignment.PulseAligner`).

    Parameters
    ----------
    I, T : np.ndarray
        Positive-convention strain segments (:func:`to_positive_strain`).

    Returns
    -------
    shift : int
        The median.
    candidates : dict of str to int or None
        ``cross0.05``, ``toe0.1``, ``toe0.15`` (``None``: T never reaches
        the crossing level).
    """
    c = t_by_crossing(I, T, T_GUESS_LEVEL)
    c = _t_onset_guess(I, T) if c is None else c
    cands: dict[str, int | None] = {f"cross{T_CROSS_LEVEL}": t_by_crossing(I, T, T_CROSS_LEVEL)}
    for top in T_TOE_TOPS:
        cands[f"toe{top}"] = t_by_toe(I, T, top, c)
    vals = [v for v in cands.values() if v is not None]
    return int(np.median(vals)), cands


def r_by_l2(I: np.ndarray, T: np.ndarray, R: np.ndarray, shift_t: int, center: int,
            pre: int = R_L2_PRE, top: float = R_L2_TOP, half: int = SEARCH_HALF_R) -> int:
    """
    R shift by amplitude least squares of R against ``I - T`` over ``[2 % foot - pre, top]``.

    Parameters
    ----------
    I, T, R : np.ndarray
        Positive-convention strain segments.
    shift_t : int
        The T shift.
    center : int
        Centre of the scanned shifts.
    pre, top, half : optional
        Window start before the foot, window end level, scan half-width.

    Returns
    -------
    int
    """
    w0 = max(0, int(_foot(I, 0.02)) - pre)
    w1 = _level_idx(I, top) + 1
    s = np.arange(center - half, center + half + 1)
    return int(s[np.argmin(_l2_scan(R, I - _shift(T, shift_t), w0, w1, s))])


def _level_times(x: np.ndarray, pk: float, levels: Sequence[float]) -> np.ndarray | None:
    a = np.flatnonzero(x >= 0.9 * pk)
    if not a.size:
        return None
    a = int(a[0])
    return np.array([_cross(x, f * pk, a) for f in levels])


class EquilibriumTiming:
    """
    :func:`equilibrium_timing` over many shift pairs, I's crossing times computed once.

    The measure the seeded search's ``'timing'`` term scores at every
    candidate pair; an elastic bar-on-bar test passes ``R`` as zeros
    (T alone against I).

    Parameters
    ----------
    I, T, R : np.ndarray
        Positive-convention strain segments (:func:`to_positive_strain`).
    levels : sequence of float, optional
        Fractions of I's peak.
    """

    def __init__(self, I: np.ndarray, T: np.ndarray, R: np.ndarray,
                 levels: Sequence[float] = R_LEVELS) -> None:
        self._T = np.asarray(T, dtype=float)
        self._R = np.asarray(R, dtype=float)
        self._levels = tuple(levels)
        self._pk, hi = _edge(np.asarray(I, dtype=float))
        self._ti = np.array([_cross(I, f * self._pk, hi) for f in self._levels])

    def __call__(self, shift_t: int, shift_r: int) -> float:
        """RMS (samples) of T + R's crossing times minus I's; ``inf`` when undefined."""
        if not np.all(np.isfinite(self._ti)):
            return float("inf")
        tt = _level_times(_shift(self._T, shift_t) + _shift(self._R, shift_r), self._pk, self._levels)
        if tt is None or not np.all(np.isfinite(tt)):
            return float("inf")
        return float(np.sqrt(np.mean((tt - self._ti) ** 2)))


def equilibrium_timing(I: np.ndarray, T: np.ndarray, R: np.ndarray, shift_t: int, shift_r: int,
                       levels: Sequence[float] = R_LEVELS) -> float:
    """
    RMS (samples) of T + R's crossing times minus I's at *levels* of I's peak.

    Parameters
    ----------
    I, T, R : np.ndarray
        Positive-convention strain segments.
    shift_t, shift_r : int
        The shift pair judged.
    levels : sequence of float, optional

    Returns
    -------
    float
        ``inf`` when T + R never reaches 0.9 of I's peak.
    """
    return EquilibriumTiming(I, T, R, levels)(shift_t, shift_r)


def r_by_timing(I: np.ndarray, T: np.ndarray, R: np.ndarray, shift_t: int, center: int,
                levels: Sequence[float] = R_LEVELS, half: int = R_HALF,
                step: int = R_STEP) -> tuple[int, float]:
    """
    R shift minimising :func:`equilibrium_timing` (grid *step*, then refined to 1).

    Parameters
    ----------
    I, T, R : np.ndarray
        Positive-convention strain segments.
    shift_t : int
        The T shift.
    center : int
        Centre of the grid.
    levels, half, step : optional

    Returns
    -------
    tuple of (int, float)
        The shift and its timing RMS.
    """
    timing = EquilibriumTiming(I, T, R, levels)

    def err(sr):
        return timing(shift_t, sr)
    grid = range(center - half, center + half + 1, step)
    s0 = min(grid, key=err)
    best = min(range(s0 - step, s0 + step + 1), key=err)
    return int(best), err(best)


def align_v2(I: np.ndarray, T: np.ndarray, R: np.ndarray) -> AlignmentDecision:
    """
    The rules' shift pair and its evidence (positive-convention strain).

    Not wired; pending the method decision: the platform aligns with the
    seeded search (:meth:`PulseAligner.align`), and this pair may become
    a check (:func:`user_shift_verdict`) and a source of its search
    bounds rather than a second aligner.

    T: the median of :func:`t_by_crossing` at :data:`T_CROSS_LEVEL`
    and :func:`t_by_toe` at each of :data:`T_TOE_TOPS` (centred on the
    10 % crossing, else the onset guess).  R given T:
    :func:`r_by_timing` around :func:`r_by_l2`; when they disagree by
    more than :data:`R_RESCUE_DISAGREE` the timing is retried from the
    onset guess and the better timing kept.

    Asks: ``"S"`` when the T estimators spread over
    :data:`ASK_T_SPREAD` or R timing and L2 disagree by more than
    :data:`ASK_R_DISAGREE`; ``"E"`` when T + R never reaches 0.9 I.
    Review notes: timing RMS over :data:`REVIEW_TIMING_RMS`, T/I under
    :data:`LOW_T_OVER_I` (they do not predict disagreement with an
    operator: precision 27-36 %).

    Parameters
    ----------
    I, T, R : np.ndarray
        :func:`to_positive_strain` of the segments.

    Returns
    -------
    AlignmentDecision
    """
    gt, gr = onset_guess(I, T, R)
    c = t_by_crossing(I, T, T_GUESS_LEVEL)
    c = gt if c is None else c
    st, cands = t_estimate(I, T)
    vals = [v for v in cands.values() if v is not None]
    rl2 = r_by_l2(I, T, R, st, gr)
    sr, terr = r_by_timing(I, T, R, st, rl2)
    rescued = False
    search_r = [gr - SEARCH_HALF_R, gr + SEARCH_HALF_R, rl2 - R_HALF, rl2 + R_HALF]
    if abs(sr - rl2) > R_RESCUE_DISAGREE:
        search_r += [gr - R_RESCUE_HALF, gr + R_RESCUE_HALF]
        sr2, terr2 = r_by_timing(I, T, R, st, gr, half=R_RESCUE_HALF)
        if terr2 < terr:
            sr, terr, rescued = sr2, terr2, True
    spread = int(max(vals) - min(vals))
    disagreement = int(abs(sr - rl2))
    t_over_i = float(np.max(T) / np.max(I))
    asks: list[Ask] = []
    review: list[str] = []
    if spread > ASK_T_SPREAD:
        asks.append(make_ask("S", f"T estimators disagree by {spread} > {ASK_T_SPREAD} samples",
                             spread_t=spread, t_candidates=cands))
    if disagreement > ASK_R_DISAGREE:
        asks.append(make_ask("S", f"R by timing ({sr}) and by amplitude ({rl2}) disagree by "
                                  f"{disagreement} > {ASK_R_DISAGREE} samples",
                             r_timing=int(sr), r_l2=int(rl2), r_disagreement=disagreement))
    if not np.isfinite(terr):
        asks.append(make_ask("E", "T + R never reaches 0.9 of the incident peak: equilibrium timing undefined"))
    elif terr > REVIEW_TIMING_RMS:
        review.append(f"equilibrium timing RMS {terr:.0f} > {REVIEW_TIMING_RMS:.0f} samples")
    if t_over_i < LOW_T_OVER_I:
        review.append(f"T/I = {t_over_i:.2f} < {LOW_T_OVER_I}: T's toe is weakly determined "
                      "(+/-300 samples typical)")
    return AlignmentDecision(
        shift_t=st, shift_r=int(sr), t_candidates=cands, r_l2=int(rl2), onset_guess=(int(gt), int(gr)),
        rescued=rescued, timing_rms=float(terr), spread_t=spread, r_disagreement=disagreement,
        t_over_i=t_over_i,
        search_t=(int(min(c - SEARCH_HALF_T, st)), int(max(c + SEARCH_HALF_T, st))),
        search_r=(int(min(search_r + [sr])), int(max(search_r + [sr]))),
        asks=tuple(asks), review=tuple(review),
    )


def spread_verdict(decision: AlignmentDecision) -> Verdict:
    """
    Check S: the T estimators agree, and R by timing agrees with R by amplitude.

    Parameters
    ----------
    decision : AlignmentDecision

    Returns
    -------
    Verdict
        ``fail`` (an ask) beyond :data:`ASK_T_SPREAD` or
        :data:`ASK_R_DISAGREE`; replaces the DE search-stability check.
    """
    limits = f"T spread <= {ASK_T_SPREAD}, |R timing - L2| <= {ASK_R_DISAGREE} samples"
    failed = decision.spread_t > ASK_T_SPREAD or decision.r_disagreement > ASK_R_DISAGREE
    detail = (f"T candidates {decision.t_candidates} (spread {decision.spread_t}); R timing "
              f"{decision.shift_r} vs L2 {decision.r_l2} ({decision.r_disagreement})"
              + ("; timing retried from the onset guess" if decision.rescued else ""))
    return Verdict("fail" if failed else "pass", float(max(decision.spread_t, decision.r_disagreement)),
                   limits, detail, {"spread_t": decision.spread_t, "r_disagreement": decision.r_disagreement})


def user_shift_verdict(given: tuple[int, int], estimate: tuple[int, int]) -> Verdict:
    """
    Check U: shifts set by hand against the rules' estimate on the same segments.

    Parameters
    ----------
    given : (int, int)
        The hand-set (or stored) shift pair.
    estimate : (int, int)
        :attr:`AlignmentDecision.shifts` on the same segments.

    Returns
    -------
    Verdict
        The worst axis gap: ``pass`` <= :data:`U_PASS`, ``warn`` <=
        :data:`U_WARN`, else ``fail`` (operator: 95 % pass, max 504).
    """
    gap_t, gap_r = abs(int(given[0]) - int(estimate[0])), abs(int(given[1]) - int(estimate[1]))
    gap = max(gap_t, gap_r)
    status: Status = "pass" if gap <= U_PASS else "warn" if gap <= U_WARN else "fail"
    return Verdict(status, float(gap), f"pass <= {U_PASS}, warn <= {U_WARN} samples",
                   f"given ({int(given[0])}, {int(given[1])}) vs rules ({int(estimate[0])}, "
                   f"{int(estimate[1])}): T {gap_t}, R {gap_r}", {"gap_t": gap_t, "gap_r": gap_r})


def equilibrium_timing_verdict(timing_rms: float) -> Verdict:
    """
    Check E: equilibrium timing on the rising edge at the chosen shifts.

    Parameters
    ----------
    timing_rms : float
        :func:`equilibrium_timing` at the chosen pair.

    Returns
    -------
    Verdict
        ``pass`` <= :data:`E_PASS`, ``warn`` <= :data:`E_WARN`, else
        ``fail`` (also when undefined).
    """
    limits = f"pass <= {E_PASS:.0f}, warn <= {E_WARN:.0f} samples"
    if not np.isfinite(timing_rms):
        return Verdict("fail", None, limits, "T + R never reaches 0.9 of the incident peak")
    status: Status = "pass" if timing_rms <= E_PASS else "warn" if timing_rms <= E_WARN else "fail"
    return Verdict(status, round(float(timing_rms), 1), limits,
                   "RMS of T + R minus I crossing times at "
                   + "/".join(f"{int(round(100 * f))}" for f in R_LEVELS) + " % of I's peak")


# ============================================================================
# 4. t = 0
# ============================================================================

def pick_front_threshold(
    session_thresholds: Sequence[float] | None, given: float | None = None,
) -> FrontThresholdDecision:
    """
    The t = 0 threshold: given, else the session's modal threshold, else the default.

    Not wired; pending the method decision: the threshold is the
    operator's deliberate per-test choice (moved forward for a more
    linear early stress-strain), so the session-mode rule may be dropped.

    Nothing in the signal predicts the operator's choice; within a series
    consistency matters more than the value (0.03 -> 0.12 moves the
    strain origin by 50-870 microstrain).  Ties go to the smallest
    value.  With no session analyses the default
    :data:`DEFAULT_FRONT_THRESHOLD` is used and an ask raised, once per
    campaign: "which t = 0 threshold does this series use?".  Validated:
    the session pick equals the operator's own threshold on 44/95 (the
    operator alternates 0.10/0.12 and 0.08/0.10 within a session).

    Parameters
    ----------
    session_thresholds : sequence of float or None
        ``dyn:hasFrontThreshold`` of the operator's other analyses in the
        same session (test date x specimen series).
    given : float or None, optional
        A threshold the caller chose; it wins.

    Returns
    -------
    FrontThresholdDecision
    """
    values = tuple(float(v) for v in (session_thresholds or ()))
    low, high = FRONT_THRESHOLD_RANGE
    if given is not None:
        review = () if low <= given <= high else (
            f"t = 0 threshold {given} outside the operators' {low}-{high}",)
        return FrontThresholdDecision(float(given), "given", values, review=review)
    if values:
        counts = Counter(round(v, _THRESHOLD_DECIMALS) for v in values)
        top = max(counts.values())
        mode = min(v for v, n in counts.items() if n == top)
        return FrontThresholdDecision(float(mode), f"session mode of {len(values)}", values)
    return FrontThresholdDecision(DEFAULT_FRONT_THRESHOLD, "default (no session analyses)", (), (
        make_ask("front_threshold", f"no analysis of this session records a t = 0 threshold: "
                                    f"{DEFAULT_FRONT_THRESHOLD} used (operators chose {low}-{high})"),))


# ============================================================================
# 5. Session consistency and data flags
# ============================================================================

def session_deviation(lags: tuple[float, float], peer_lags: Sequence[tuple[float, float]]) -> SessionDecision:
    """
    One test's raw lags against the median of its session's other tests.

    Not wired; pending the method decision (the session's neighbouring
    tests may instead seed the search bounds).

    ``L_R`` is set by the bar geometry alone, so it repeats within a
    session (operator scatter median 83, these rules' 48 samples);
    ``L_T`` also carries the specimen (median scatter ~170).

    Parameters
    ----------
    lags : (float, float)
        This test's ``(L_T, L_R)`` (:func:`raw_lags`).
    peer_lags : sequence of (float, float)
        The other tests of the session (same date, bars and gauges).

    Returns
    -------
    SessionDecision
        No deviation with fewer than :data:`SESSION_MIN_TESTS` tests.
    """
    n = len(peer_lags)
    if n + 1 < SESSION_MIN_TESTS:
        return SessionDecision(None, None, n)
    med = np.median(np.asarray(peer_lags, float), axis=0)
    dt, dr = float(lags[0] - med[0]), float(lags[1] - med[1])
    asks: list[Ask] = []
    review: list[str] = []
    if abs(dt) > ASK_SESSION_T or abs(dr) > ASK_SESSION_R:
        asks.append(make_ask("G", f"raw lags off the session median by T {dt:+.0f}, R {dr:+.0f} samples "
                                  "(gauge geometry, specimen seating or a gap, or a wrong pulse)",
                             deviation=[dt, dr], n_peers=n))
    elif abs(dt) > REVIEW_SESSION_T or abs(dr) > REVIEW_SESSION_R:
        review.append(f"raw lags off the session median by T {dt:+.0f}, R {dr:+.0f} samples")
    return SessionDecision((dt, dr), (float(med[0]), float(med[1])), n, tuple(asks), tuple(review))


def session_deviations(lags: Mapping[str, tuple[float, float]]) -> dict[str, SessionDecision]:
    """
    :func:`session_deviation` of every test of one session, leave-one-out.

    Parameters
    ----------
    lags : mapping of str to (float, float)
        Test ID -> ``(L_T, L_R)``.

    Returns
    -------
    dict of str to SessionDecision
    """
    names = list(lags)
    return {name: session_deviation(lags[name], [lags[o] for o in names if o != name]) for name in names}


def session_verdict(decision: SessionDecision) -> Verdict:
    """
    Check G: one test's raw lags against its session.

    Parameters
    ----------
    decision : SessionDecision

    Returns
    -------
    Verdict
        ``fail`` (an ask) beyond the ask limits, ``warn`` beyond the
        review limits, ``n/a`` in a session too small to judge.
    """
    limits = (f"|dL_T| <= {ASK_SESSION_T}, |dL_R| <= {ASK_SESSION_R} "
              f"(review {REVIEW_SESSION_T}/{REVIEW_SESSION_R}) samples")
    if decision.deviation is None:
        return Verdict("n/a", None, limits, f"{decision.n_peers + 1} test(s) in the session; "
                                            f"needs {SESSION_MIN_TESTS}")
    dt, dr = decision.deviation
    status: Status = "fail" if decision.asks else "warn" if decision.review else "pass"
    return Verdict(status, round(max(abs(dt), abs(dr)), 1), limits,
                   f"raw lags off the median of {decision.n_peers} session tests by T {dt:+.0f}, R {dr:+.0f}",
                   {"deviation": [dt, dr], "median": decision.median, "n_peers": decision.n_peers})


def session_wave_speed_flag(speeds: Sequence[float | None]) -> Verdict:
    """
    Check D2: the session's median incident -> reflected wave speed in the band.

    A whole session off is metadata (the incident gauge distance), not
    windows; ``fail`` asks for the session's gauge geometry.

    Parameters
    ----------
    speeds : sequence of float or None
        Check 2 values (m/s) of the session's tests.

    Returns
    -------
    Verdict
    """
    limits = f"session median {WAVE_SPEED_MIN:.0f}-{WAVE_SPEED_MAX:.0f} m/s"
    values = [float(v) for v in speeds if v is not None and np.isfinite(v)]
    if len(values) < SESSION_MIN_TESTS:
        return Verdict("n/a", None, limits, f"{len(values)} wave speed(s) in the session; "
                                            f"needs {SESSION_MIN_TESTS}")
    med = float(np.median(values))
    ok = WAVE_SPEED_MIN <= med <= WAVE_SPEED_MAX
    return Verdict("pass" if ok else "fail", round(med, 1), limits,
                   f"median of {len(values)} tests" + ("" if ok else
                   ": the incident gauge distance (or the bar wave speed) of this session is suspect"),
                   {"n": len(values)})


def session_gauge_distance_flag(implied: Sequence[float | None], catalog: float | None) -> Verdict:
    """
    Check D3: the session's median implied transmitted gauge distance vs the catalog.

    Per-test values are noisy on slow T toes (A356 +/-2000-4000
    samples), so a single test never decides.

    Parameters
    ----------
    implied : sequence of float or None
        Implied transmitted gauge distances (m) of the session's tests.
    catalog : float or None
        The gauge's catalog ``dyn:hasDistanceFromSpecimen`` (m).

    Returns
    -------
    Verdict
        ``fail`` beyond :data:`GAUGE_DISTANCE_TOLERANCE` asks for the
        catalog distance.
    """
    limits = f"within {GAUGE_DISTANCE_TOLERANCE:.0%} of the catalog"
    values = [float(v) for v in implied if v is not None and np.isfinite(v)]
    if not catalog or len(values) < SESSION_MIN_TESTS:
        return Verdict("n/a", None, limits, f"{len(values)} implied distance(s); needs {SESSION_MIN_TESTS} "
                                            "and a catalog distance")
    med = float(np.median(values))
    rel = med / float(catalog) - 1.0
    ok = abs(rel) <= GAUGE_DISTANCE_TOLERANCE
    return Verdict("pass" if ok else "fail", round(rel, 4), limits,
                   f"median implied {med * 1e3:.0f} mm vs catalog {float(catalog) * 1e3:.1f} mm "
                   f"({len(values)} tests)", {"median_implied": med, "catalog": float(catalog)})
