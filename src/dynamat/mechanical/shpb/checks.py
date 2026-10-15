"""
Acceptance checks for an SHPB analysis, without the GUI.

Role
----
An operator accepts an SHPB analysis by looking at it: the raw traces
and the detected windows, the segments, the equilibrium figure, the
start of the stress-strain curve.  This module replaces those looks
with nine quantitative checks, each returning ``pass`` / ``warn`` /
``fail`` (or ``n/a``) with the value it judged, so an agent or a batch
run can accept or flag an analysis the same way every time:

1. **Windows replay** -- re-detecting with the stored parameters gives
   the stored windows (``n/a`` for windows the caller supplied).
2. **Bar wave speed** -- ``2 d_inc / (t_reflected - t_incident)`` from
   the raw arrivals lies in 4750-5100 m/s.
3. **Transmitted lag** -- the raw transmitted arrival lies within 1500
   samples of the geometric expectation (catalog wave speeds).
4. **Pulse duration** -- the incident's 50 % width over ``2L/C``
   (striker length, catalog striker wave speed) lies in 0.85-1.05.
5. **Segment containment** -- each pulse's main lobe (5 % of peak)
   keeps 500 samples from both segment edges, and the centring move
   drops under 0.5 % of the window's energy.
6. **Scoring region** -- the alignment scores at least 200 samples.
7. **Shift bounds** -- each searched shift sits at least 20 samples
   inside its bounds (``n/a`` for shifts the operator set).
8. **Search stability** -- three seeded searches agree within 10
   samples and the score basin is at most 200 samples wide.
9. **Equilibrium** -- the Stage-4 equilibrium metrics (FBC plateau,
   CCC, NRMSE, SRCV) within their trust-card bands.

**Elastic bar-on-bar tests** (``CheckInputs.is_elastic``: two pulses,
no specimen, no reflected wave) run the same nine numbers with these
substitutions: check 2 measures the bar wave speed from the incident ->
transmitted arrivals, ``(d_inc + d_trs) / (t_transmitted - t_incident)``
(the quantity the record stores as ``dyn:hasMeasuredWaveSpeed``), in
the same band; check 7 judges the transmitted shift only; check 8
repeats the one-dimensional elastic search and its basin along T; check
9 judges the transmission coefficient ``TC`` (the calibration
certificate's value) with the trust card's own band
(:func:`~dynamat.mechanical.shpb.metrics.thresholds.assess_tc`).  Checks
1, 3, 4, 5 and 6 apply unchanged: the windows, the transmitted arrival,
the striker pulse length, the segment edges and the scoring region are
the same operations on the two pulses.

:func:`run_checks` takes a :class:`CheckInputs` (raw signals, the
analysis choices, the geometry in SI) and returns a :class:`CheckReport`;
:func:`write_diagnostics` writes its JSON and a 4-panel PNG
(raw traces with windows and expected arrivals; segments with edge
margins; the aligned equilibrium figure with the scoring region and
science window; the score map over the shift pair with the bounds, the
chosen point and the geometric prediction); :func:`write_batch_report`
writes one HTML page over many reports, failures first.

Thresholds are module constants, each with the corpus evidence it
rests on (the 145 aligned specimen tests of the 2026-10-13 data tree;
sample counts at the lab's 12.5 ns sampling).

Ontology Terms
--------------
None read or written here: inputs are plain numbers and arrays.  The
values come from ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams``
/ ``dyn:AlignmentParams`` (``dyn:hasWindowSource``,
``dyn:hasShiftSource``, ``dyn:hasAlignmentSeed``), the bars' material
``dyn:hasWaveSpeed`` and the gauges' ``dyn:hasDistanceFromSpecimen``,
through :func:`check_inputs_from_state`.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- scoring
  region, score terms, geometric shifts, the seeded search
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` -- detection and
  segmentation replayed here
- :mod:`dynamat.mechanical.shpb.metrics.thresholds` -- the Stage-4
  bands of check 9
- :mod:`dynamat.services.shpb_tests` -- runs the checks on every
  headless analysis
"""

from __future__ import annotations

import html
import json
import logging
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .core.pulse_alignment import (
    DEFAULT_FRONT_THRESHOLD,
    PulseAligner,
    geometric_shifts,
)
from .core.pulse_windows import PulseDetector, Segment
from .metrics import thresholds as T

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

Status = Literal["pass", "warn", "fail", "n/a"]

_DYN = "https://dynamat.utep.edu/ontology#"
_USER_SOURCE = "User"   # dyn:hasWindowSource / dyn:hasShiftSource, set by hand

# --- 2. Bar wave speed (m/s) from the incident -> reflected arrivals ---
# Corpus: 4534-5058 m/s (5th-95th pct), median 4883; 16 of 143 outside.
WAVE_SPEED_MIN: float = 4750.0
WAVE_SPEED_MAX: float = 5100.0

# --- 3. Transmitted arrival vs geometry (samples) ---
# Corpus: raw transmitted front minus the catalog expectation is within
# +/-1500 samples on the gauge pairs whose catalog distances hold; the
# StrainGauge_SHPB_002 pairs sit ~5200 samples late (their timing
# implies ~1216 mm, not the catalog 914.4 mm).
LAG_TOLERANCE_SAMPLES: int = 1500

# --- 4. Incident 50 % width / (2L/C) ---
# Corpus: 0.87-0.995 (5th-95th pct), median 0.955; 8 of 143 outside.
DURATION_RATIO_MIN: float = 0.85
DURATION_RATIO_MAX: float = 1.05

# --- 5. Segment containment ---
# Corpus: 31 of 429 segmented pulses kept under 500 samples between the
# main lobe and a segment edge; the old circular centring wrapped more
# than 0.5 % of the energy on 29.
LOBE_MARGIN_MIN: int = 500
DROPPED_ENERGY_MAX: float = 0.005

# --- 6. Scoring region (samples) ---
# Corpus: 3 samples on 121 of 145 before the S1 fix, 582-3363 after.
SCORING_REGION_MIN: int = 200

# --- 7. Distance of a searched shift from its bounds (samples) ---
# Corpus: 83 of 145 stored shifts sit on a search bound.
BOUND_MARGIN_MIN: int = 20

# --- 8. Search stability ---
# Three seeded searches must agree within 10 samples per shift; the
# score basin (fitness within 0.005 of the best along each axis, probed
# +/-300 samples in steps of 5) at most 200 samples wide.  Corpus
# replays of the unseeded search: the stored-optimum basins ran
# 450-605 samples wide (SS316A356-0072), runs differed by up to 24.
SEED_RUNS: int = 3
SEED_AGREEMENT_SAMPLES: int = 10
BASIN_WIDTH_MAX: int = 200
_BASIN_TOLERANCE: float = 0.005
_BASIN_HALF_SPAN: int = 300
_BASIN_STEP: int = 5

# --- 9. Stage-4 equilibrium bands (the trust card's own assessors) ---
_EQUILIBRIUM_METRICS = (
    ("FBC_Plateau", T.assess_fbc),
    ("CCC", T.assess_ccc),
    ("NRMSE", T.assess_nrmse),
    ("SRCV", T.assess_srcv),
)
# Elastic tests: the bar-to-bar transmission coefficient instead.
_ELASTIC_METRICS = (
    ("TC", T.assess_tc),
)

# Arrival detection on a raw trace: fraction of the pulse peak defining
# the front (walking back from the peak) and the 50 % width.
_FRONT_FRAC: float = 0.10
_WIDTH_FRAC: float = 0.50
# Main lobe of a segmented pulse: samples above this fraction of its peak.
_LOBE_FRAC: float = 0.05
# The raw arrival is searched in the window widened by this fraction of
# its length on each side (a front can precede the detected window).
_ARRIVAL_MARGIN_FRAC: float = 0.2

# Score map: points per axis, and the half-span around the chosen point
# when the bounds are narrower.  An elastic test's map is one curve over T.
_MAP_POINTS: int = 41
_MAP_POINTS_ELASTIC: int = 201
_MAP_MIN_HALF_SPAN: int = 600

_PULSES = ("incident", "transmitted", "reflected")
_ELASTIC_PULSES = ("incident", "transmitted")
_STATUS_RANK = {"fail": 0, "warn": 1, "pass": 2, "n/a": 3}


# ============================================================================
# Inputs / results
# ============================================================================

@dataclass(frozen=True)
class DetectionReplay:
    """The parameters a stored pulse window was detected with."""

    pulse_points: int
    k_trials: tuple[float, ...]
    polarity: str
    min_separation: int | None = None
    lower_bound: int | None = None
    upper_bound: int | None = None
    metric: str = "median"


@dataclass
class CheckInputs:
    """
    Everything the checks judge, in SI.

    Attributes
    ----------
    test_id : str
        For the report.
    incident_signal, transmitted_signal : np.ndarray
        The raw incident-bar channel (incident and reflected pulses) and
        transmission-bar channel.
    sampling_interval : float
        Seconds per sample.
    windows : dict of str to (int, int)
        Pulse windows the analysis used, per pulse.
    polarity : dict of str to str
        ``"compressive"`` / ``"tensile"`` per pulse.
    segment_points, segment_threshold, sign_tolerance
        Segmentation parameters.
    shifts : tuple of (int, int)
        The analysis's ``(shift_t, shift_r)``.
    bounds_t, bounds_r : tuple of (int, int)
        Their search bounds.
    k_linear, weights, front_threshold
        Alignment parameters.
    window_source, shift_source : str
        ``"User"`` (set by hand) or ``"Computed"``.
    seed : int or None
        The search seed; check 8 runs seeds ``seed .. seed + 2``.
    stored_windows : dict or None
        Windows the record stores (check 1); ``None`` when there is no
        stored analysis to compare.
    detection : dict of str to DetectionReplay or None
        Parameters to replay detection with (check 1).
    incident_gauge_distance, transmitted_gauge_distance : float or None
        Gauge-to-specimen distances (m).
    incident_wave_speed, transmitted_wave_speed, striker_wave_speed : float or None
        Catalog bar wave speeds (m/s), never measured ones.
    striker_length : float or None
        Striker length (m).
    equilibrium : mapping of str to float or None
        Stage-4 metric values by name (``FBC_Plateau``, ``CCC``,
        ``NRMSE``, ``SRCV``); for an elastic test, ``TC``.
    science_window : tuple of (int, int) or None
        Science window in the aligned frame (panel 3 only).
    rise_time_s : float or None
        Incident 10-85 % rise time; reported with its proposed front
        threshold.
    run_search : bool
        ``False`` skips check 8 (three searches) and the score map.
    strain_factors : tuple of (float, float) or None
        Volts-to-strain factors of the incident and transmission gauges,
        for the fitness's ``'toe'`` / ``'timing'`` terms (``None``: volts).
    is_elastic : bool
        An elastic bar-on-bar test (incident and transmitted pulses
        only); see the module docstring for the checks it changes.
    """

    test_id: str
    incident_signal: np.ndarray
    transmitted_signal: np.ndarray
    sampling_interval: float
    windows: dict[str, tuple[int, int]]
    polarity: dict[str, str]
    segment_points: int
    segment_threshold: float
    sign_tolerance: float
    shifts: tuple[int, int]
    bounds_t: tuple[int, int]
    bounds_r: tuple[int, int]
    k_linear: float = 0.35
    weights: dict[str, float] | None = None
    front_threshold: float = DEFAULT_FRONT_THRESHOLD
    window_source: str = "Computed"
    shift_source: str = "Computed"
    seed: int | None = 1
    stored_windows: dict[str, tuple[int, int]] | None = None
    detection: dict[str, DetectionReplay] | None = None
    incident_gauge_distance: float | None = None
    transmitted_gauge_distance: float | None = None
    incident_wave_speed: float | None = None
    transmitted_wave_speed: float | None = None
    striker_length: float | None = None
    striker_wave_speed: float | None = None
    equilibrium: Mapping[str, float] | None = None
    science_window: tuple[int, int] | None = None
    rise_time_s: float | None = None
    run_search: bool = True
    strain_factors: tuple[float, float] | None = None
    is_elastic: bool = False


def _pulses(inputs: CheckInputs) -> tuple[str, ...]:
    """The pulses of the test: two on an elastic test, three otherwise."""
    return _ELASTIC_PULSES if inputs.is_elastic else _PULSES


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict."""

    number: int
    key: str
    title: str
    status: Status
    value: float | None = None
    unit: str | None = None
    limits: str = ""
    detail: str = ""


@dataclass
class CheckReport:
    """
    Every check on one analysis, plus what the diagnostics plot needs.

    Attributes
    ----------
    test_id : str
    results : list of CheckResult
        Checks 1-9, in order.
    facts : dict
        JSON-ready measured quantities (arrivals, geometric shifts,
        scoring region, proposed front threshold, ...).
    context : dict
        Arrays and objects for :func:`write_diagnostics`; not serialised.
    """

    test_id: str
    results: list[CheckResult] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)
    context: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def status(self) -> Status:
        """The worst status over the checks that ran (``n/a`` when none did)."""
        ran = [r.status for r in self.results if r.status != "n/a"]
        return min(ran, key=_STATUS_RANK.get) if ran else "n/a"

    @property
    def failures(self) -> list[CheckResult]:
        """Checks that failed."""
        return [r for r in self.results if r.status == "fail"]

    @property
    def warnings(self) -> list[CheckResult]:
        """Checks that warned."""
        return [r for r in self.results if r.status == "warn"]

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (results and facts, not the plot context)."""
        return {
            "test_id": self.test_id,
            "status": self.status,
            "results": [asdict(r) for r in self.results],
            "facts": self.facts,
        }


# ============================================================================
# Running the checks
# ============================================================================

def run_checks(inputs: CheckInputs) -> CheckReport:
    """
    Run checks 1-9 on one analysis.

    Parameters
    ----------
    inputs : CheckInputs
        The analysis (see :class:`CheckInputs`).

    Returns
    -------
    CheckReport
        Never raises for bad data: a check that cannot run reports
        ``n/a`` with the reason.
    """
    report = CheckReport(test_id=inputs.test_id)
    ctx = report.context
    ctx["inputs"] = inputs
    signals = {"incident": inputs.incident_signal, "transmitted": inputs.transmitted_signal,
               "reflected": inputs.incident_signal}

    segments: dict[str, Segment] = {}
    for pulse in _PULSES:
        if pulse not in inputs.windows:
            continue
        segments[pulse] = PulseDetector(
            pulse_points=max(10, inputs.windows[pulse][1] - inputs.windows[pulse][0]),
            polarity=inputs.polarity.get(pulse, "compressive"),
        ).segment(
            signals[pulse], inputs.windows[pulse], inputs.segment_points,
            polarity=inputs.polarity.get(pulse, "compressive"),
            thresh_ratio=inputs.segment_threshold, sign_tolerance=inputs.sign_tolerance,
        )
    ctx["segments"] = segments
    arrivals = {
        pulse: _raw_arrival(signals[pulse], inputs.windows[pulse],
                            inputs.polarity.get(pulse, "compressive"))
        for pulse in _PULSES if pulse in inputs.windows
    }
    ctx["arrivals"] = arrivals
    report.facts["arrivals"] = {p: a for p, a in arrivals.items()}
    geometry = _geometry(inputs, segments, arrivals)
    ctx["geometry"] = geometry
    report.facts["geometry"] = {k: v for k, v in geometry.items() if not isinstance(v, np.ndarray)}

    aligner = PulseAligner(
        bar_wave_speed=inputs.incident_wave_speed or 1.0, specimen_height=1.0,
        k_linear=inputs.k_linear, weights=dict(inputs.weights) if inputs.weights else None,
        front_threshold=inputs.front_threshold, strain_factors=inputs.strain_factors,
    )
    ctx["aligner"] = aligner
    report.facts["proposed_front_threshold"] = PulseAligner.propose_front_threshold(inputs.rise_time_s)
    report.facts["rise_time_s"] = inputs.rise_time_s

    report.results = [
        _check_windows(inputs, signals),
        _check_wave_speed(inputs, arrivals),
        _check_transmitted_lag(inputs, geometry),
        _check_duration(inputs, arrivals),
        _check_containment(inputs, signals, segments),
        _check_scoring_region(inputs, segments, report),
        _check_bounds(inputs),
        _check_search(inputs, segments, aligner, report),
        _check_equilibrium(inputs),
    ]
    return report


def _check_windows(inputs: CheckInputs, signals: dict[str, np.ndarray]) -> CheckResult:
    title = "Replayed windows equal stored windows"
    if inputs.window_source == _USER_SOURCE:
        return CheckResult(1, "windows_replay", title, "n/a",
                           detail="windows supplied by hand (dyn:hasWindowSource \"User\")")
    if not inputs.stored_windows or not inputs.detection:
        return CheckResult(1, "windows_replay", title, "n/a", detail="no stored windows to replay")
    worst = 0
    notes = []
    for pulse, params in inputs.detection.items():
        stored = inputs.stored_windows.get(pulse)
        if stored is None:
            continue
        try:
            replayed = PulseDetector(
                pulse_points=int(params.pulse_points), k_trials=params.k_trials,
                polarity=params.polarity, min_separation=params.min_separation,
            ).find_window(signals[pulse], lower_bound=params.lower_bound,
                          upper_bound=params.upper_bound, metric=params.metric)
        except Exception as exc:  # detection failure is a check result, not an error
            notes.append(f"{pulse}: replay failed ({exc})")
            worst = max(worst, 10 ** 9)
            continue
        delta = max(abs(int(replayed[0]) - int(stored[0])), abs(int(replayed[1]) - int(stored[1])))
        worst = max(worst, delta)
        if delta:
            notes.append(f"{pulse}: replayed {tuple(map(int, replayed))} vs stored {tuple(stored)}")
    status: Status = "pass" if worst == 0 else "fail"
    return CheckResult(1, "windows_replay", title, status, float(min(worst, 10 ** 9)), "samples",
                       "0 samples", "; ".join(notes) or "all windows reproduce exactly")


def _check_wave_speed(inputs: CheckInputs, arrivals: dict[str, dict]) -> CheckResult:
    if inputs.is_elastic:
        return _check_elastic_wave_speed(inputs, arrivals)
    title = "Incident -> reflected bar wave speed"
    limits = f"{WAVE_SPEED_MIN:.0f}-{WAVE_SPEED_MAX:.0f} m/s"
    if not inputs.incident_gauge_distance or "reflected" not in arrivals or "incident" not in arrivals:
        return CheckResult(2, "wave_speed", title, "n/a", limits=limits,
                           detail="needs the incident gauge distance and both arrivals")
    lag = arrivals["reflected"]["front"] - arrivals["incident"]["front"]
    if lag <= 0:
        return CheckResult(2, "wave_speed", title, "fail", None, "m/s", limits,
                           "reflected front does not follow the incident front")
    speed = 2.0 * inputs.incident_gauge_distance / (lag * inputs.sampling_interval)
    status: Status = "pass" if WAVE_SPEED_MIN <= speed <= WAVE_SPEED_MAX else "fail"
    return CheckResult(2, "wave_speed", title, status, round(speed, 1), "m/s", limits,
                       f"2 x {inputs.incident_gauge_distance * 1e3:.1f} mm over {lag} samples")


def _check_elastic_wave_speed(inputs: CheckInputs, arrivals: dict[str, dict]) -> CheckResult:
    """Check 2 of an elastic test: the wave crosses both gauges' distances to the bar interface."""
    title = "Incident -> transmitted bar wave speed (bar-on-bar)"
    limits = f"{WAVE_SPEED_MIN:.0f}-{WAVE_SPEED_MAX:.0f} m/s"
    d_i, d_t = inputs.incident_gauge_distance, inputs.transmitted_gauge_distance
    if not d_i or not d_t or "transmitted" not in arrivals or "incident" not in arrivals:
        return CheckResult(2, "wave_speed", title, "n/a", limits=limits,
                           detail="needs both gauge distances and both arrivals")
    lag = arrivals["transmitted"]["front"] - arrivals["incident"]["front"]
    if lag <= 0:
        return CheckResult(2, "wave_speed", title, "fail", None, "m/s", limits,
                           "transmitted front does not follow the incident front")
    speed = (d_i + d_t) / (lag * inputs.sampling_interval)
    status: Status = "pass" if WAVE_SPEED_MIN <= speed <= WAVE_SPEED_MAX else "fail"
    return CheckResult(2, "wave_speed", title, status, round(speed, 1), "m/s", limits,
                       f"({d_i * 1e3:.1f} + {d_t * 1e3:.1f}) mm over {lag} samples")


def _check_transmitted_lag(inputs: CheckInputs, geometry: dict[str, Any]) -> CheckResult:
    title = "Incident -> transmitted lag vs geometry"
    limits = f"within +/-{LAG_TOLERANCE_SAMPLES} samples"
    if geometry.get("lag_t") is None or geometry.get("measured_lag_t") is None:
        return CheckResult(3, "transmitted_lag", title, "n/a", limits=limits,
                           detail="needs both gauge distances and catalog wave speeds")
    deviation = geometry["measured_lag_t"] - geometry["lag_t"]
    status: Status = "pass" if abs(deviation) <= LAG_TOLERANCE_SAMPLES else "fail"
    implied = geometry.get("implied_transmitted_distance")
    detail = (f"measured {geometry['measured_lag_t']} vs expected {geometry['lag_t']:.0f} samples"
              + (f"; timing implies a transmitted gauge distance of {implied * 1e3:.0f} mm"
                 if implied and status == "fail" else ""))
    return CheckResult(3, "transmitted_lag", title, status, round(deviation, 1), "samples", limits, detail)


def _check_duration(inputs: CheckInputs, arrivals: dict[str, dict]) -> CheckResult:
    title = "Incident 50 % width / (2L/C)"
    limits = f"{DURATION_RATIO_MIN}-{DURATION_RATIO_MAX}"
    if not inputs.striker_length or not inputs.striker_wave_speed or "incident" not in arrivals:
        return CheckResult(4, "pulse_duration", title, "n/a", limits=limits,
                           detail="needs the striker length and catalog wave speed")
    expected = 2.0 * inputs.striker_length / inputs.striker_wave_speed
    width = arrivals["incident"]["width"] * inputs.sampling_interval
    ratio = width / expected
    status: Status = "pass" if DURATION_RATIO_MIN <= ratio <= DURATION_RATIO_MAX else "fail"
    return CheckResult(4, "pulse_duration", title, status, round(ratio, 4), None, limits,
                       f"{width * 1e6:.1f} us over 2L/C = {expected * 1e6:.1f} us "
                       f"(striker {inputs.striker_length * 1e3:.1f} mm)")


def _check_containment(
    inputs: CheckInputs, signals: dict[str, np.ndarray], segments: dict[str, Segment],
) -> CheckResult:
    title = "Segment containment (lobe margins, dropped energy)"
    limits = f">= {LOBE_MARGIN_MIN} samples; dropped < {DROPPED_ENERGY_MAX:.1%}"
    if not segments:
        return CheckResult(5, "containment", title, "n/a", limits=limits, detail="no segments")
    worst_margin = None
    worst_dropped = 0.0
    notes = []
    for pulse, seg in segments.items():
        front, back = _lobe(seg.data)
        margin = min(front, len(seg.data) - back)
        dropped = _dropped_energy(signals[pulse], seg, inputs.segment_points)
        worst_margin = margin if worst_margin is None else min(worst_margin, margin)
        worst_dropped = max(worst_dropped, dropped)
        if margin < LOBE_MARGIN_MIN or dropped >= DROPPED_ENERGY_MAX:
            notes.append(f"{pulse}: margin {margin}, dropped {dropped:.2%}")
    status: Status = "fail" if notes else "pass"
    return CheckResult(5, "containment", title, status, float(worst_margin), "samples", limits,
                       "; ".join(notes) or f"worst margin {worst_margin}, worst dropped {worst_dropped:.3%}")


def _check_scoring_region(
    inputs: CheckInputs, segments: dict[str, Segment], report: CheckReport,
) -> CheckResult:
    title = "Alignment scoring region"
    limits = f">= {SCORING_REGION_MIN} samples"
    seg = segments.get("incident")
    if seg is None:
        return CheckResult(6, "scoring_region", title, "n/a", limits=limits, detail="no incident segment")
    start, end = PulseAligner.scoring_region(seg.data, inputs.k_linear)
    report.facts["scoring_region"] = [start, end]
    report.context["scoring_region"] = (start, end)
    length = end - start
    status: Status = "pass" if length >= SCORING_REGION_MIN else "fail"
    return CheckResult(6, "scoring_region", title, status, float(length), "samples", limits,
                       f"[{start}, {end})")


def _check_bounds(inputs: CheckInputs) -> CheckResult:
    title = "Shifts inside their search bounds"
    limits = f">= {BOUND_MARGIN_MIN} samples from a bound"
    if inputs.shift_source == _USER_SOURCE:
        return CheckResult(7, "shift_bounds", title, "n/a", limits=limits,
                           detail="shifts set by hand (dyn:hasShiftSource \"User\")")
    margins = []
    notes = []
    searched = [("T", inputs.shifts[0], inputs.bounds_t)]
    if not inputs.is_elastic:   # an elastic test has no reflected shift
        searched.append(("R", inputs.shifts[1], inputs.bounds_r))
    for name, shift, bounds in searched:
        lo, hi = bounds
        if lo == hi:
            continue
        margin = min(shift - lo, hi - shift)
        margins.append(margin)
        if margin < BOUND_MARGIN_MIN:
            notes.append(f"{name} = {shift} is {margin} from [{lo}, {hi}]")
    if not margins:
        return CheckResult(7, "shift_bounds", title, "n/a", limits=limits, detail="no searched shift")
    status: Status = "fail" if notes else "pass"
    return CheckResult(7, "shift_bounds", title, status, float(min(margins)), "samples", limits,
                       "; ".join(notes) or ("the shift is clear of its bounds" if inputs.is_elastic
                                            else "both shifts clear of their bounds"))


def _check_search(
    inputs: CheckInputs, segments: dict[str, Segment], aligner: PulseAligner, report: CheckReport,
) -> CheckResult:
    if inputs.is_elastic:
        return _check_elastic_search(inputs, segments, aligner, report)
    title = "Search stability (seeded runs, basin width)"
    limits = (f"runs within {SEED_AGREEMENT_SAMPLES} samples; basin <= {BASIN_WIDTH_MAX} samples")
    if not all(p in segments for p in _PULSES):
        return CheckResult(8, "search_stability", title, "n/a", limits=limits, detail="needs three segments")
    inc, trs, ref = (segments[p].data for p in _PULSES)
    if inputs.run_search:
        geometric = report.context.get("geometry", {}).get("shifts")
        report.context["score_map"] = _score_map(inputs, aligner, inc, trs, ref, geometric)
    if inputs.shift_source == _USER_SOURCE:
        return CheckResult(8, "search_stability", title, "n/a", limits=limits,
                           detail="shifts set by hand: no search to repeat")
    if not inputs.run_search:
        return CheckResult(8, "search_stability", title, "n/a", limits=limits, detail="search runs skipped")
    t = np.arange(len(inc), dtype=float)
    base = inputs.seed if inputs.seed is not None else 1
    runs = []
    for k in range(SEED_RUNS):
        _, _, _, st, sr = aligner.align(inc, trs, ref, t, search_bounds_t=inputs.bounds_t,
                                        search_bounds_r=inputs.bounds_r, seed=base + k)
        runs.append((st, sr))
    spread = max(max(r[0] for r in runs) - min(r[0] for r in runs),
                 max(r[1] for r in runs) - min(r[1] for r in runs))
    idx = PulseAligner._find_linear_region(inc, inputs.k_linear)
    basin_t = _basin_width(aligner, inc, trs, ref, idx, inputs.shifts, axis=0)
    basin_r = _basin_width(aligner, inc, trs, ref, idx, inputs.shifts, axis=1)
    report.facts["seeded_runs"] = runs
    report.facts["basin_width"] = {"T": basin_t, "R": basin_r}
    basin = max(basin_t, basin_r)
    if spread > SEED_AGREEMENT_SAMPLES:
        status: Status = "fail"
    elif basin > BASIN_WIDTH_MAX:
        status = "warn"
    else:
        status = "pass"
    return CheckResult(8, "search_stability", title, status, float(spread), "samples", limits,
                       f"runs {runs}; basin T {basin_t}, R {basin_r} samples")


def _check_elastic_search(
    inputs: CheckInputs, segments: dict[str, Segment], aligner: PulseAligner, report: CheckReport,
) -> CheckResult:
    """Check 8 of an elastic test: the one-dimensional search over T, repeated."""
    title = "Search stability (seeded runs, basin width; elastic, T only)"
    limits = (f"runs within {SEED_AGREEMENT_SAMPLES} samples; basin <= {BASIN_WIDTH_MAX} samples")
    if not all(p in segments for p in _ELASTIC_PULSES):
        return CheckResult(8, "search_stability", title, "n/a", limits=limits, detail="needs two segments")
    inc, trs = segments["incident"].data, segments["transmitted"].data
    if inputs.run_search:
        geometric = report.context.get("geometry", {}).get("shifts")
        report.context["score_map"] = _score_curve(inputs, aligner, inc, trs, geometric)
    if inputs.shift_source == _USER_SOURCE:
        return CheckResult(8, "search_stability", title, "n/a", limits=limits,
                           detail="shift set by hand: no search to repeat")
    if not inputs.run_search:
        return CheckResult(8, "search_stability", title, "n/a", limits=limits, detail="search runs skipped")
    t = np.arange(len(inc), dtype=float)
    base = inputs.seed if inputs.seed is not None else 1
    runs = [int(aligner.align_elastic(inc, trs, t, search_bounds_t=inputs.bounds_t, seed=base + k)[2])
            for k in range(SEED_RUNS)]
    spread = max(runs) - min(runs)
    idx = PulseAligner._find_linear_region(inc, inputs.k_linear)
    offsets = np.arange(-_BASIN_HALF_SPAN, _BASIN_HALF_SPAN + 1, _BASIN_STEP)
    values = np.array([-aligner._elastic_fitness((inputs.shifts[0] + int(off),), inc, trs, idx)
                       for off in offsets])
    basin = int(_BASIN_STEP * np.sum(values >= values.max() - _BASIN_TOLERANCE))
    report.facts["seeded_runs"] = runs
    report.facts["basin_width"] = {"T": basin}
    if spread > SEED_AGREEMENT_SAMPLES:
        status: Status = "fail"
    elif basin > BASIN_WIDTH_MAX:
        status = "warn"
    else:
        status = "pass"
    return CheckResult(8, "search_stability", title, status, float(spread), "samples", limits,
                       f"runs {runs}; basin T {basin} samples")


def _check_equilibrium(inputs: CheckInputs) -> CheckResult:
    if inputs.is_elastic:
        title = "Bar-to-bar transmission coefficient band"
        limits = "TC within its trust-card band (0.95-1.05 pass, 0.90-1.10 acceptable)"
        key, metrics, missing = "transmission_coefficient", _ELASTIC_METRICS, "no transmission coefficient"
    else:
        title = "Stage-4 equilibrium bands"
        limits = "FBC plateau, CCC, NRMSE, SRCV within their trust-card bands"
        key, metrics, missing = "equilibrium", _EQUILIBRIUM_METRICS, "no equilibrium metrics"
    values = dict(inputs.equilibrium or {})
    tiers = {}
    for name, assess in metrics:
        value = values.get(name)
        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue
        tiers[name] = (float(value), assess(float(value)).tier)
    if not tiers:
        return CheckResult(9, key, title, "n/a", limits=limits, detail=missing)
    if any(t == "Failed" for _, t in tiers.values()):
        status: Status = "fail"
    elif any(t != "Pass" for _, t in tiers.values()):
        status = "warn"
    else:
        status = "pass"
    detail = ", ".join(f"{n} {v:.4g} ({t})" for n, (v, t) in tiers.items())
    worst = tiers.get("FBC_Plateau", next(iter(tiers.values())))[0]
    return CheckResult(9, key, title, status, worst, None, limits, detail)


# ============================================================================
# Measurement helpers
# ============================================================================

def _raw_arrival(signal: np.ndarray, window: tuple[int, int], polarity: str) -> dict[str, int]:
    """Front (10 % of peak, walking back) and 50 % width of the pulse near *window*."""
    signal = np.asarray(signal, dtype=float)
    start, end = int(window[0]), int(window[1])
    margin = int(_ARRIVAL_MARGIN_FRAC * max(end - start, 1))
    lo, hi = max(0, start - margin), min(len(signal), end + margin)
    baseline = float(np.median(signal[:max(1, lo)])) if lo > 0 else 0.0
    x = signal[lo:hi] - baseline
    x = -x if polarity == "compressive" else x
    x = np.clip(x, 0.0, None)
    if x.size == 0 or not np.any(x > 0):
        return {"front": start, "peak": start, "width": 0}
    peak = int(np.argmax(x))
    front = _crossing_before(x, peak, _FRONT_FRAC)
    half_front = _crossing_before(x, peak, _WIDTH_FRAC)
    after = np.flatnonzero(x[peak:] < _WIDTH_FRAC * x[peak])
    half_back = peak + int(after[0]) if after.size else len(x)
    return {"front": lo + front, "peak": lo + peak, "width": int(half_back - half_front)}


def _crossing_before(x: np.ndarray, peak: int, frac: float) -> int:
    below = np.flatnonzero(x[:peak + 1] < frac * x[peak])
    return int(below[-1]) + 1 if below.size else 0


def _lobe(data: np.ndarray) -> tuple[int, int]:
    """``[front, back)`` of the main lobe: above 5 % of the peak around it."""
    x = np.abs(np.asarray(data, dtype=float))
    if x.size == 0 or not np.any(x > 0):
        return 0, len(x)
    peak = int(np.argmax(x))
    front = _crossing_before(x, peak, _LOBE_FRAC)
    after = np.flatnonzero(x[peak:] < _LOBE_FRAC * x[peak])
    back = peak + int(after[0]) if after.size else len(x)
    return front, back


def _dropped_energy(signal: np.ndarray, seg: Segment, n_points: int) -> float:
    """Energy fraction of the widened window that the centring move dropped."""
    signal = np.asarray(signal, dtype=float)
    start = seg.context_start
    context = np.zeros(n_points)
    hi = min(start + n_points, len(signal))
    if hi > start:
        context[:hi - start] = signal[start:hi]
    total = float(np.sum(context ** 2))
    if total == 0 or seg.centering_shift == 0:
        return 0.0
    shift = seg.centering_shift
    dropped = context[n_points - shift:] if shift > 0 else context[:-shift]
    return float(np.sum(dropped ** 2) / total)


def _geometry(inputs: CheckInputs, segments: dict[str, Segment], arrivals: dict[str, dict]) -> dict[str, Any]:
    """Expected lags / shifts from the catalog geometry, and what the raw arrivals imply."""
    out: dict[str, Any] = {}
    dt = inputs.sampling_interval
    d_i, d_t = inputs.incident_gauge_distance, inputs.transmitted_gauge_distance
    c_i = inputs.incident_wave_speed
    c_t = inputs.transmitted_wave_speed or c_i
    if not (d_i and d_t and c_i):
        return out
    out["lag_t"] = (d_i / c_i + d_t / c_t) / dt
    out["lag_r"] = 2.0 * d_i / c_i / dt
    if "incident" in arrivals and "transmitted" in arrivals:
        measured = arrivals["transmitted"]["front"] - arrivals["incident"]["front"]
        out["measured_lag_t"] = int(measured)
        out["implied_transmitted_distance"] = c_t * (measured * dt - d_i / c_i)
    if "incident" in arrivals and "reflected" in arrivals:
        out["measured_lag_r"] = int(arrivals["reflected"]["front"] - arrivals["incident"]["front"])
    pulses = _pulses(inputs)
    if all(p in segments for p in pulses):
        out["shifts"] = list(geometric_shifts(
            {p: segments[p].raw_start for p in pulses},
            incident_gauge_distance=d_i, transmitted_gauge_distance=d_t,
            incident_wave_speed=c_i, transmitted_wave_speed=c_t, sampling_interval=dt,
        ))
    return out


def _basin_width(aligner, inc, trs, ref, idx, shifts, axis: int) -> int:
    """Samples along one axis where the fitness stays within tolerance of its best."""
    offsets = np.arange(-_BASIN_HALF_SPAN, _BASIN_HALF_SPAN + 1, _BASIN_STEP)
    values = []
    for off in offsets:
        pair = [shifts[0], shifts[1]]
        pair[axis] += int(off)
        values.append(-aligner._fitness_function(tuple(pair), inc, trs, ref, idx, None))
    values = np.array(values)
    return int(_BASIN_STEP * np.sum(values >= values.max() - _BASIN_TOLERANCE))


def _score_map(inputs: CheckInputs, aligner, inc, trs, ref, geometric=None) -> dict[str, Any]:
    """Fitness on a grid over (T, R) covering the bounds, the chosen point and the geometry."""
    st, sr = inputs.shifts
    ts_needed = [inputs.bounds_t[0], inputs.bounds_t[1], st - _MAP_MIN_HALF_SPAN, st + _MAP_MIN_HALF_SPAN]
    rs_needed = [inputs.bounds_r[0], inputs.bounds_r[1], sr - _MAP_MIN_HALF_SPAN, sr + _MAP_MIN_HALF_SPAN]
    if geometric:
        ts_needed += [geometric[0] - 100, geometric[0] + 100]
        rs_needed += [geometric[1] - 100, geometric[1] + 100]
    t_lo, t_hi = int(min(ts_needed)), int(max(ts_needed))
    r_lo, r_hi = int(min(rs_needed)), int(max(rs_needed))
    ts = np.linspace(t_lo, t_hi, _MAP_POINTS).round().astype(int)
    rs = np.linspace(r_lo, r_hi, _MAP_POINTS).round().astype(int)
    idx = PulseAligner._find_linear_region(inc, inputs.k_linear)
    grid = np.empty((len(rs), len(ts)))
    for i, r in enumerate(rs):
        for j, t in enumerate(ts):
            grid[i, j] = -aligner._fitness_function((int(t), int(r)), inc, trs, ref, idx, None)
    return {"t": ts, "r": rs, "fitness": grid}


def _score_curve(inputs: CheckInputs, aligner, inc, trs, geometric=None) -> dict[str, Any]:
    """Elastic fitness over T covering the bounds, the chosen shift and the geometry."""
    st = inputs.shifts[0]
    needed = [inputs.bounds_t[0], inputs.bounds_t[1], st - _MAP_MIN_HALF_SPAN, st + _MAP_MIN_HALF_SPAN]
    if geometric:
        needed += [geometric[0] - 100, geometric[0] + 100]
    ts = np.unique(np.linspace(min(needed), max(needed), _MAP_POINTS_ELASTIC).round().astype(int))
    idx = PulseAligner._find_linear_region(inc, inputs.k_linear)
    fitness = np.array([-aligner._elastic_fitness((int(t),), inc, trs, idx) for t in ts])
    return {"t": ts, "fitness": fitness}


# ============================================================================
# Building the inputs from an analysis state
# ============================================================================

def check_inputs_from_state(
    state: Any,
    ontology_manager: OntologyManager,
    *,
    test_id: str | None = None,
    stored_windows: dict[str, tuple[int, int]] | None = None,
    equilibrium: Mapping[str, float] | None = None,
    run_search: bool = True,
) -> CheckInputs:
    """
    :class:`CheckInputs` from an SHPB analysis state.

    Reads the attributes the wizard's ``SHPBAnalysisState`` and the
    headless pipeline state share: ``raw_df`` (canonical columns),
    ``column_mapping``, ``sampling_interval`` (us), ``pulse_windows``,
    ``detection_form_data`` / ``segmentation_form_data`` /
    ``alignment_form_data`` (property-URI keyed), ``equipment_properties``
    (stored units: mm, m/s), ``metrics_result`` (optional), ``is_elastic``
    (an elastic test: the incident and transmitted pulses only, check 9
    on ``TC``).  Lengths and speeds are converted to SI through the
    ontology's ``dyn:hasUnit``.

    Parameters
    ----------
    state : object
        The analysis state.
    ontology_manager : OntologyManager
        For unit conversion.
    test_id : str or None, optional
        Report label; defaults to ``state.test_id``.
    stored_windows : dict or None, optional
        The record's stored windows, for check 1.
    equilibrium : mapping or None, optional
        Stage-4 values; defaults to ``state.metrics_result``'s.
    run_search : bool, optional
        As :attr:`CheckInputs.run_search`.

    Returns
    -------
    CheckInputs
    """
    from dynamat.mechanical.shpb.pipeline import (  # lazy: io chain
        alignment_weights, resolve_raw_column, strain_factors,
    )
    from dynamat.ontology.query import extract_numeric_value

    to_si = ontology_manager.domain_queries.convert_property_to_si
    raw = state.raw_df
    inc_col = resolve_raw_column(raw, "incident", getattr(state, "column_mapping", {}))
    trs_col = resolve_raw_column(raw, "transmitted", getattr(state, "column_mapping", {}))
    det = state.detection_form_data or {}
    seg = state.segmentation_form_data or {}
    align = state.alignment_form_data or {}

    def num(form, name, default=None):
        """A numeric field of a property-URI keyed form dict (QV dicts unwrapped)."""
        raw_value = form.get(_DYN + name)
        value = extract_numeric_value(raw_value) if raw_value is not None else None
        return default if value is None else value

    is_elastic = bool(getattr(state, "is_elastic", False))
    pulses = _ELASTIC_PULSES if is_elastic else _PULSES
    polarity = {p: _polarity(det.get(p, {}).get(_DYN + "hasDetectionPolarity")) for p in pulses}
    detection = {}
    for pulse in pulses:
        form = det.get(pulse)
        if not form:
            continue
        detection[pulse] = DetectionReplay(
            pulse_points=int(num(form, "hasPulsePoints", 15000)),
            k_trials=_k_trials(form.get(_DYN + "hasKTrials")),
            polarity=polarity[pulse],
            min_separation=_int_or_none(num(form, "hasMinSeparation")),
            lower_bound=_int_or_none(num(form, "hasDetectionLowerBound")),
            upper_bound=_int_or_none(num(form, "hasDetectionUpperBound")),
            metric="peak" if "peak" in str(form.get(_DYN + "hasSelectionMetric", "")).lower() else "median",
        )
    window_source = next((str(f.get(_DYN + "hasWindowSource")) for f in det.values()
                          if f.get(_DYN + "hasWindowSource")), "Computed")

    eq = getattr(state, "equipment_properties", None) or {}

    def si(value, prop):
        number = extract_numeric_value(value)
        return to_si(float(number), prop) if number else None

    inc_bar, trs_bar, striker = eq.get("incident_bar", {}), eq.get("transmission_bar", {}), eq.get("striker_bar", {})
    inc_gauge, trs_gauge = eq.get("incident_gauge", {}), eq.get("transmission_gauge", {})

    weights = alignment_weights(align)
    metrics = getattr(state, "metrics_result", None)
    if equilibrium is None and metrics is not None:
        judged = dict(_ELASTIC_METRICS if is_elastic else _EQUILIBRIUM_METRICS)
        equilibrium = {name: mv.value for name, mv in metrics.metrics.items()
                       if name in judged and not mv.skipped}
    science = getattr(metrics, "science_window", None) if metrics is not None else None
    rise = None
    dsi = metrics.metrics.get("DSI") if metrics is not None else None
    if dsi is not None and dsi.context:
        rise = dsi.context.get("rise_time_s")

    return CheckInputs(
        test_id=test_id or getattr(state, "test_id", None) or "test",
        incident_signal=raw[inc_col].to_numpy(dtype=float),
        transmitted_signal=raw[trs_col].to_numpy(dtype=float),
        sampling_interval=float(state.sampling_interval) * 1e-6,
        windows={p: tuple(map(int, w)) for p, w in (state.pulse_windows or {}).items() if p in pulses},
        polarity=polarity,
        segment_points=int(num(seg, "hasSegmentPoints", None) or num(align, "hasCenteredSegmentPoints", 25000)),
        segment_threshold=float(num(seg, "hasSegmentThreshold", 0.01)),
        sign_tolerance=float(num(seg, "hasSegmentSignTolerance", 0.0) or 0.0),
        shifts=(int(num(align, "hasTransmittedShiftValue", 0)), int(num(align, "hasReflectedShiftValue", 0) or 0)),
        bounds_t=(int(num(align, "hasTransmittedSearchMin", 0)), int(num(align, "hasTransmittedSearchMax", 0))),
        bounds_r=(int(num(align, "hasReflectedSearchMin", 0)), int(num(align, "hasReflectedSearchMax", 0))),
        k_linear=float(num(align, "hasKLinear", 0.35)),
        weights=weights,
        front_threshold=float(num(align, "hasFrontThreshold", DEFAULT_FRONT_THRESHOLD)),
        window_source=window_source,
        shift_source=str(align.get(_DYN + "hasShiftSource") or "Computed"),
        seed=_int_or_none(num(align, "hasAlignmentSeed")) or 1,
        stored_windows=stored_windows,
        detection=detection or None,
        incident_gauge_distance=si(inc_gauge.get("distance_from_specimen"), "dyn:hasDistanceFromSpecimen"),
        transmitted_gauge_distance=si(trs_gauge.get("distance_from_specimen"), "dyn:hasDistanceFromSpecimen"),
        incident_wave_speed=si(inc_bar.get("wave_speed"), "dyn:hasWaveSpeed"),
        transmitted_wave_speed=si(trs_bar.get("wave_speed"), "dyn:hasWaveSpeed"),
        striker_length=si(striker.get("length"), "dyn:hasOriginalLength"),
        striker_wave_speed=si(striker.get("wave_speed"), "dyn:hasWaveSpeed"),
        equilibrium=equilibrium,
        science_window=(science.start_idx, science.end_idx) if science is not None else None,
        rise_time_s=rise,
        run_search=run_search,
        strain_factors=strain_factors(eq),
        is_elastic=is_elastic,
    )


def _polarity(value: Any) -> str:
    return "tensile" if "tensile" in str(value or "").lower() else "compressive"


def _k_trials(value: Any) -> tuple[float, ...]:
    parts = [p.strip() for p in str(value or "6000,4000,2000").replace(";", ",").split(",")]
    return tuple(float(p) for p in parts if p)


def _int_or_none(value: Any) -> int | None:
    return int(value) if value is not None else None


# ============================================================================
# Diagnostics: JSON, 4-panel PNG, batch HTML
# ============================================================================

def write_diagnostics(report: CheckReport, out_dir: Path | str) -> dict[str, Path]:
    """
    Write a report's JSON and its 4-panel diagnostic PNG.

    Parameters
    ----------
    report : CheckReport
        From :func:`run_checks` (its plot context is used).
    out_dir : pathlib.Path or str
        Created if missing.

    Returns
    -------
    dict of str to pathlib.Path
        ``{"json": ..., "png": ...}``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = report.test_id.replace("-", "_")
    json_path = out / f"{stem}_checks.json"
    json_path.write_text(json.dumps(report.to_dict(), indent=1, default=_json_default), encoding="utf-8")
    png_path = out / f"{stem}_checks.png"
    _plot(report, png_path)
    return {"json": json_path, "png": png_path}


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _plot(report: CheckReport, path: Path) -> None:
    """The 4-panel figure (Agg canvas: no pyplot, no global backend)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ctx = report.context
    inputs: CheckInputs = ctx["inputs"]
    dt_us = inputs.sampling_interval * 1e6
    fig = Figure(figsize=(14, 10), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.suptitle(f"{report.test_id}: {report.status.upper()}  ("
                 + ", ".join(f"{r.number}:{r.status}" for r in report.results) + ")", fontsize=10)

    # 1. Raw traces, windows, expected arrivals
    ax = axes[0, 0]
    for signal, label, colour in ((inputs.incident_signal, "incident bar", "tab:blue"),
                                  (inputs.transmitted_signal, "transmission bar", "tab:red")):
        ax.plot(np.arange(len(signal)) * dt_us, signal, lw=0.6, color=colour, label=label)
    for pulse, (s, e) in inputs.windows.items():
        ax.axvspan(s * dt_us, e * dt_us, alpha=0.12, color={"incident": "tab:blue",
                   "transmitted": "tab:red", "reflected": "tab:green"}[pulse])
    geometry = ctx.get("geometry", {})
    arrivals = ctx.get("arrivals", {})
    if "incident" in arrivals and geometry.get("lag_t") is not None:
        x0 = arrivals["incident"]["front"]
        ax.axvline(x0 * dt_us, color="tab:blue", ls=":", lw=1)
        ax.axvline((x0 + geometry["lag_t"]) * dt_us, color="tab:red", ls="--", lw=1, label="expected transmitted")
        if not inputs.is_elastic:
            ax.axvline((x0 + geometry["lag_r"]) * dt_us, color="tab:green", ls="--", lw=1,
                       label="expected reflected")
    ax.set_title("Raw traces, windows, expected arrivals (catalog c)", fontsize=9)
    ax.set_xlabel("time (us)")
    ax.legend(fontsize=7)

    # 2. Segments with edge margins
    ax = axes[0, 1]
    for pulse, seg in ctx.get("segments", {}).items():
        peak = np.max(np.abs(seg.data)) or 1.0
        ax.plot(seg.data / peak, lw=0.7, label=pulse)
        front, back = _lobe(seg.data)
        ax.axvline(front, lw=0.5, ls=":", color="gray")
        ax.axvline(back, lw=0.5, ls=":", color="gray")
    n = inputs.segment_points
    for edge in (LOBE_MARGIN_MIN, n - LOBE_MARGIN_MIN):
        ax.axvline(edge, color="k", lw=0.8, ls="--")
    ax.set_title(f"Segments (normalised), {LOBE_MARGIN_MIN}-sample edge margins", fontsize=9)
    ax.set_xlabel("segment sample")
    ax.legend(fontsize=7)

    # 3. Aligned equilibrium figure
    ax = axes[1, 0]
    segments = ctx.get("segments", {})
    if all(p in segments for p in _PULSES):
        inc, trs, ref = PulseAligner.apply_shifts(
            segments["incident"].data, segments["transmitted"].data, segments["reflected"].data,
            *inputs.shifts)
        _, front = PulseAligner.compute_aligned_time(inc, 1.0, front_thresh=inputs.front_threshold)
        t = (np.arange(len(inc)) - front) * dt_us
        ax.plot(t, inc, lw=0.8, color="tab:blue", label="incident")
        ax.plot(t, trs - ref, lw=0.8, color="tab:red", label="transmitted - reflected")
        region = ctx.get("scoring_region")
        if region:
            ax.axvspan((region[0] - front) * dt_us, (region[1] - front) * dt_us, alpha=0.2,
                       color="orange", label="scoring region")
        if inputs.science_window:
            s, e = inputs.science_window
            ax.axvspan((s - front) * dt_us, (e - front) * dt_us, alpha=0.08, color="green",
                       label="science window")
        ax.axvline(0, color="k", lw=0.6, ls="--")
    if inputs.is_elastic and all(p in segments for p in _ELASTIC_PULSES):
        inc, trs, _ = PulseAligner.apply_shifts(
            segments["incident"].data, segments["transmitted"].data, None, inputs.shifts[0], 0)
        _, front = PulseAligner.compute_aligned_time(inc, 1.0, front_thresh=inputs.front_threshold)
        t = (np.arange(len(inc)) - front) * dt_us
        ax.plot(t, inc, lw=0.8, color="tab:blue", label="incident")
        ax.plot(t, trs, lw=0.8, color="tab:red", label="transmitted")
        region = ctx.get("scoring_region")
        if region:
            ax.axvspan((region[0] - front) * dt_us, (region[1] - front) * dt_us, alpha=0.2,
                       color="orange", label="scoring region")
        ax.axvline(0, color="k", lw=0.6, ls="--")
        ax.set_title(f"Bar-on-bar transmission (T = {inputs.shifts[0]})", fontsize=9)
    else:
        ax.set_title(f"Equilibrium (T = {inputs.shifts[0]}, R = {inputs.shifts[1]})", fontsize=9)
    ax.set_xlabel("time from t = 0 (us)")
    ax.legend(fontsize=7)

    # 4. Score map (an elastic test: one curve over T)
    ax = axes[1, 1]
    score = ctx.get("score_map")
    if score is not None and inputs.is_elastic:
        ax.plot(score["t"], score["fitness"], lw=0.9, color="tab:purple")
        ax.axvspan(*inputs.bounds_t, alpha=0.12, color="gray", label="bounds")
        ax.axvline(inputs.shifts[0], color="r", lw=1, label="chosen")
        if geometry.get("shifts"):
            ax.axvline(geometry["shifts"][0], color="k", ls="--", lw=1, label="geometry")
        ax.set_title("Elastic score over T", fontsize=9)
        ax.set_xlabel("transmitted shift T (samples)")
        ax.set_ylabel("fitness")
        ax.legend(fontsize=7)
    elif score is not None:
        mesh = ax.pcolormesh(score["t"], score["r"], score["fitness"], shading="nearest", cmap="viridis")
        fig.colorbar(mesh, ax=ax, label="fitness")
        bt, br = inputs.bounds_t, inputs.bounds_r
        ax.plot([bt[0], bt[1], bt[1], bt[0], bt[0]], [br[0], br[0], br[1], br[1], br[0]],
                color="w", lw=1, label="bounds")
        ax.plot(*inputs.shifts, "r*", ms=12, label="chosen")
        if geometry.get("shifts"):
            ax.plot(*geometry["shifts"], "wx", ms=10, mew=2, label="geometry")
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "score map not computed", ha="center", va="center", transform=ax.transAxes)
    if not (score is not None and inputs.is_elastic):
        ax.set_title("Score over (T, R)", fontsize=9)
        ax.set_xlabel("transmitted shift T (samples)")
        ax.set_ylabel("reflected shift R (samples)")

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path)


def write_batch_report(
    reports: list[CheckReport | Mapping[str, Any]], path: Path | str,
    *, images: Mapping[str, str] | None = None, title: str = "SHPB acceptance checks",
) -> Path:
    """
    One HTML page over many reports: failures first, then warnings, then passes.

    Parameters
    ----------
    reports : list of CheckReport or dict
        Reports, or their :meth:`CheckReport.to_dict` form.
    path : pathlib.Path or str
        Output file.
    images : mapping of str to str or None, optional
        Test ID -> diagnostic PNG path (relative to the page) to link.
    title : str, optional
        Page title.

    Returns
    -------
    pathlib.Path
    """
    rows = [r.to_dict() if isinstance(r, CheckReport) else dict(r) for r in reports]
    rows.sort(key=lambda r: (_STATUS_RANK.get(r["status"], 3), r["test_id"]))
    counts = {s: sum(1 for r in rows if r["status"] == s) for s in ("fail", "warn", "pass", "n/a")}
    colours = {"fail": "#f8d7da", "warn": "#fff3cd", "pass": "#d4edda", "n/a": "#eeeeee"}
    numbers = range(1, 10)
    head = "".join(f"<th>{n}</th>" for n in numbers)
    body = []
    for r in rows:
        by_number = {c["number"]: c for c in r["results"]}
        cells = []
        for n in numbers:
            c = by_number.get(n)
            if c is None:
                cells.append("<td></td>")
                continue
            tip = html.escape(f"{c['title']}: {c['value']} {c['unit'] or ''} ({c['limits']}) {c['detail']}")
            cells.append(f"<td style='background:{colours[c['status']]}' title=\"{tip}\">{c['status']}</td>")
        link = (images or {}).get(r["test_id"])
        name = (f"<a href='{html.escape(link)}'>{html.escape(r['test_id'])}</a>" if link
                else html.escape(r["test_id"]))
        failed = "; ".join(f"{c['number']} {c['detail']}" for c in r["results"] if c["status"] == "fail")
        body.append(f"<tr><td>{name}</td><td style='background:{colours[r['status']]}'>{r['status']}</td>"
                    f"{''.join(cells)}<td>{html.escape(failed)}</td></tr>")
    legend = "".join(f"<li>{n}: {html.escape(t)}</li>" for n, t in _CHECK_TITLES.items())
    page = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title>"
        "<style>body{font-family:sans-serif;font-size:13px} table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:2px 6px} td:last-child{max-width:700px}</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p>{len(rows)} tests: {counts['fail']} fail, {counts['warn']} warn, {counts['pass']} pass, "
        f"{counts['n/a']} n/a. Hover a cell for the value and limits.</p><ol>{legend}</ol>"
        f"<table><tr><th>test</th><th>overall</th>{head}<th>failures</th></tr>{''.join(body)}</table>"
        "</body></html>"
    )
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out


_CHECK_TITLES = {
    1: "Replayed windows equal stored windows",
    2: f"Incident -> reflected bar wave speed {WAVE_SPEED_MIN:.0f}-{WAVE_SPEED_MAX:.0f} m/s",
    3: f"Incident -> transmitted lag within +/-{LAG_TOLERANCE_SAMPLES} samples of geometry",
    4: f"Incident 50 % width / (2L/C) in {DURATION_RATIO_MIN}-{DURATION_RATIO_MAX}",
    5: f"Lobe margin >= {LOBE_MARGIN_MIN} samples, dropped energy < {DROPPED_ENERGY_MAX:.1%}",
    6: f"Scoring region >= {SCORING_REGION_MIN} samples",
    7: f"Searched shifts >= {BOUND_MARGIN_MIN} samples inside their bounds",
    8: f"{SEED_RUNS} seeded runs within {SEED_AGREEMENT_SAMPLES} samples, basin <= {BASIN_WIDTH_MAX} samples",
    9: "Stage-4 equilibrium bands (FBC plateau, CCC, NRMSE, SRCV)",
}
