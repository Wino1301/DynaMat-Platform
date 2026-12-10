"""
Acceptance checks for an SHPB analysis, without the GUI.

Role
----
An operator accepts an SHPB analysis by looking at it: the raw traces
and the detected windows, the segments, the equilibrium figure, the
start of the stress-strain curve.  This module replaces those looks
with quantitative checks, each returning ``pass`` / ``warn`` / ``fail``
(or ``n/a``) with the value it judged, so an agent or a batch run can
accept or flag an analysis the same way every time:

1. **Replay** -- re-detecting with the stored parameters gives the
   stored windows (``n/a`` for windows the caller supplied), and one
   seeded search on the stored box and seed gives the stored shifts
   (``n/a`` for shifts set by hand; skipped with the search checks).
2. **Bar wave speed** -- ``2 d_inc / (t_reflected - t_incident)`` from
   the arrivals lies within -4.0 % / +3.1 % of the incident bar
   material's wave speed (``dyn:hasWaveSpeed``, its consensus when it has
   one; since 2026-11-23, before which the band was the C350 corpus's
   4750-5100 m/s for every bar, failing the ST4140 DCS bars' 5075-5124
   m/s).  On C350 (4947.2 m/s) the fractions give the old band.  A bar
   with no wave speed is judged on the old band.  An arrival is read on the
   pulse's segment (:func:`~dynamat.mechanical.shpb.core.pulse_characteristics.segment_arrival`:
   the peak walked back to 10 %, mapped to the raw trace), never on the
   detected window alone (it can sit mid-pulse) nor on the whole trace
   (a later wave can carry its peak); ruled 2026-10-23.
3. **Transmitted lag** -- the transmitted arrival lies within 1500
   samples of the geometric expectation (catalog wave speeds).
4. **Pulse duration** -- the incident's 50 % width over ``2L/C``
   (striker length, catalog striker wave speed) lies in 0.85-1.05.
5. **Segment containment** -- each pulse's main lobe (5 % of peak)
   keeps 500 samples from both segment edges, and the centring move
   drops under 0.5 % of the window's energy.
6. **Scoring region** -- the alignment scores at least 200 samples.
7. **Shift evidence** (key ``"U"`` / ``"S"``,
   :mod:`~dynamat.mechanical.shpb.core.decision_rules`) -- shifts set by
   hand against the v2 estimate on the same segments (U: pass <= 300,
   warn <= 600 samples); searched shifts: the v2 estimators agree (S: T
   spread <= 250, R timing vs amplitude <= 300).
8. **Equilibrium timing** (key ``"E"``) -- RMS of the crossing-time gaps
   of T + R against I at 10/25/50/75 % of I's peak at the chosen pair
   (pass <= 320, warn <= 450 samples; the operators' p95 / max).
9. **Equilibrium bands** -- the Stage-4 equilibrium metrics (FBC
   plateau, CCC, NRMSE, SRCV) against their trust-card bands: a **test
   descriptor**, never a failure (the operators' own analyses pass all
   four on 5 of 95), ``warn`` when a band is missed.
10. **Pulse-anchored windows** -- each detected window's centre within
    half a pulse of the matched-filter window
    (:func:`~dynamat.mechanical.shpb.core.decision_rules.anchored_windows`);
    ``warn`` otherwise (one of the two picked another wave).
11. **t = 0 threshold** (a descriptor) -- the toe strain
    (:func:`toe_strain`: the 1-wave strain when the 1-wave stress first
    reaches 30 % of its peak) at the chosen threshold, ``warn`` above
    1.5 %, with the toe strain each candidate threshold 0.02 .. 0.20
    would give (``facts["front_threshold"]``, plot panels 5 and 6), so the
    operator sees the trade.  The threshold stays the operator's
    per-test choice: nothing applies a candidate, and the alignment does
    not depend on it.  A stress already above zero at t = 0 is the pulse
    start, never flagged.
12. **Loading slope vs E** (key ``"elastic_slope"``, added 2026-11-30)
    -- the 1-wave loading slope (the 10-40 %-of-peak fit of
    :func:`~dynamat.mechanical.shpb.report.curve_results`) over the
    specimen material's ``dyn:hasElasticModulus``: ``warn`` above
    ``1 +`` :data:`E_REFERENCE_TOLERANCE` (stiffer than the material,
    which the T / R timing or t = 0 explains, never the material), a slope
    as far below is noted only; the 0.2 % offset yield is reported beside
    it, since the shifts that move the slope move the yield too.  The
    wizard's results page shows the same numbers
    (:func:`elastic_slope`).

**The response end** (2026-12-10).  The checks that read the specimen
response read it up to the operator's ``dyn:hasResponseEndIndex``
(:attr:`CheckInputs.response_end`): check 11's 1-wave start and its peak,
check 12's slope (:func:`elastic_slope`, on
:func:`~dynamat.mechanical.shpb.pipeline.response_results`), and check 9
through the trust card, whose metrics are evaluated up to it.  The other
checks judge the raw traces, the windows, the segments and the
alignment, which the end does not change.  Panel 3 marks it.

Checks 7 to 10 were reworked on 2026-10-15: the search-region and
seed-agreement checks (old 7 / 8) judged the old search, and the
two-pass seeded ensemble reports its own spreads (``facts["alignment_search"]``
when the caller passes them); the shift replay moved into check 1.

**Elastic bar-on-bar tests** (``CheckInputs.is_elastic``: two pulses,
no specimen, no reflected wave) run the same numbers with these
substitutions: check 2 measures the bar wave speed from the incident ->
transmitted arrivals, ``(d_inc + d_trs) / (t_transmitted - t_incident)``
(:func:`~dynamat.mechanical.shpb.core.pulse_characteristics.calculate_measured_wave_speed`,
the function that computes the record's ``dyn:hasMeasuredWaveSpeed``, so
the check shows the stored value), in the same band (around the incident
bar material's wave speed); checks 7 and 8 are ``n/a`` (the v2 estimators are
three-pulse rules); check 9 judges the transmission coefficient ``TC``
(the calibration certificate's value) with the trust card's own band
(:func:`~dynamat.mechanical.shpb.metrics.thresholds.assess_tc`), a
calibration quantity that can fail.  Checks 1, 3, 4, 5, 6 and 10 apply
unchanged: the windows, the shift replay, the transmitted arrival, the
striker pulse length, the segment edges, the scoring region and the
anchored windows are the same operations on the two pulses.

:func:`run_checks` takes a :class:`CheckInputs` (raw signals, the
analysis choices, the geometry in SI) and returns a :class:`CheckReport`;
:func:`write_diagnostics` writes its JSON and a 6-panel PNG
(raw traces with windows and expected arrivals; segments with edge
margins; the aligned equilibrium figure with the scoring region and
science window; the score map over the shift pair with the bounds, the
chosen point and the geometric prediction; the start of the 1-wave
stress-strain curve at the chosen and the extreme candidate thresholds;
the candidate thresholds' toe strains); :func:`write_batch_report`
writes one HTML page over many reports, failures first.

Thresholds are module constants, each with the corpus evidence it
rests on (the 145 aligned specimen tests of the 2026-10-13 data tree;
sample counts at the lab's 12.5 ns sampling).

Ontology Terms
--------------
None read or written here: inputs are plain numbers and arrays.  The
values come from ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams``
/ ``dyn:AlignmentParams`` (the operator's windows, the weights), the
alignment's results and search (``dc:source`` on ``dyn:hasTransmittedShift`` /
``dyn:hasReflectedShift``: the computed shifts and the operator's over
them, the latter applied; the last ``dyn:ShiftSearchPass`` box and the
chosen ``dyn:ShiftSearchRun``'s ``dyn:hasSeed``, or a legacy record's
``dyn:hasShiftSource`` / search bounds / ``dyn:hasAlignmentSeed``, as
``state.shift_search``), the bars' material ``dyn:hasWaveSpeed`` and the
gauges' ``dyn:hasDistanceFromSpecimen``, through
:func:`check_inputs_from_state`; the specimen's ``dyn:hasMaterial`` and
its ``dyn:hasElasticModulus`` (check 12), through :func:`elastic_slope`.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- scoring
  region, score terms, geometric shifts, the seeded search
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` -- detection and
  segmentation replayed here
- :mod:`dynamat.mechanical.shpb.metrics.thresholds` -- the Stage-4
  bands of check 9
- :mod:`dynamat.mechanical.shpb.core.decision_rules` -- the v2
  estimators and verdicts of checks 7 and 8, the anchored windows of
  check 10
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
from .core import decision_rules as D
from .core.pulse_characteristics import calculate_measured_wave_speed, segment_arrival
from .core.pulse_windows import PulseDetector, Segment
from .core.stress_strain import _integrate_from_origin
from .metrics import thresholds as T

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

Status = Literal["pass", "warn", "fail", "n/a"]

_DYN = "https://dynamat.utep.edu/ontology#"
_USER_SOURCE = "User"   # dyn:hasWindowSource / dc:source on a result shift, set by hand

# --- 2. Bar wave speed (m/s) from the incident -> reflected arrivals ---
# Corpus (C350): 4534-5058 m/s (5th-95th pct), median 4883; 16 of 143 outside
# 4750-5100, which is -4.0 % / +3.1 % of the C350 consensus 4947.2 m/s.  The
# band is those fractions of the incident bar material's wave speed, so each
# bar material is judged against its own (ST4140 5078.7: 4876-5236 m/s).
WAVE_SPEED_LOW_FRAC: float = 0.040
WAVE_SPEED_HIGH_FRAC: float = 0.031
# The band when the incident bar has no wave speed (the C350 corpus band).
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

# --- 7 / 8. Shift evidence and equilibrium timing: the bands live with the
# estimators (decision_rules.U_PASS / U_WARN, ASK_T_SPREAD / ASK_R_DISAGREE,
# E_PASS / E_WARN), validated on the 95 operator-revised analyses.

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

# --- 10. Pulse-anchored windows ---
# A detected window whose centre lies further than this fraction of a pulse
# (2L/c of the logged striker) from the matched-filter window's centre is
# flagged.  95 operator-revised analyses, ontology-default detection
# (2026-10-15): flags 30 of the 50 wrong pulses, 10 of the 235 right ones.
# The criterion "the windows overlap" flagged 1 of the 50.
_ANCHOR_CENTRE_FRAC: float = 0.5

# --- 11. The t = 0 threshold descriptor (the toe strain) ---
#: The candidate t = 0 thresholds tabulated beside the chosen one (0.02 .. 0.20).
FRONT_THRESHOLD_CANDIDATES: tuple[float, ...] = tuple(round(0.02 * k, 2) for k in range(1, 11))
#: The toe strain is the 1-wave strain when the 1-wave stress first reaches
#: this fraction of its peak, a yield-like level.  95 operator-revised
#: analyses at their own thresholds (2026-10-15): 0.3 gives medians 0.12 %
#: (SS316), 0.24 % (A356), 0.20 % overall, the user's "yield near 0.2 %";
#: 0.5 sits up the hardening curve (median 6 %), 0.2 in the elastic rise
#: (0.01 %).
TOE_STRESS_FRACTION: float = 0.3
#: Above this toe strain the start of the curve is flagged (a warning, never a
#: failure): the user's example of an "exponential" start (500 MPa near 1.5 %
#: strain).  The operators' own analyses exceed it on 7 of 95 (p93); 0.002
#: would flag 51 of 95, 0.005 20, 0.02 5.
TOE_STRAIN_FLAG: float = 0.015

# --- 12. Loading slope vs the material's elastic modulus ---
#: The 1-wave loading slope (E: the least-squares slope between 10 % and 40 %
#: of the peak stress, :func:`~dynamat.mechanical.shpb.report.curve_results`)
#: more than this fraction above the material's ``dyn:hasElasticModulus``
#: warns: a curve stiffer than the material is not physical (the T / R timing
#: or t = 0 is off).  As far below is noted, never flagged: an SHPB loading
#: branch usually sits under the static modulus (SS316 median 0.68 x).
#: Al7075-T6 (2026-11-25): median 2.94 x as stored, 0.93-1.10 after the
#: T + R re-timing of 2026-11-30.  The dashboard's ``e_over_ref`` flag reads
#: the same constant.
E_REFERENCE_TOLERANCE: float = 0.30

# Main lobe of a segmented pulse: samples above this fraction of its peak.
_LOBE_FRAC: float = 0.05

# Score map: points per axis, and the half-span around the chosen point
# when the bounds are narrower.  An elastic test's map is one curve over T.
_MAP_POINTS: int = 41
_MAP_POINTS_ELASTIC: int = 201
_MAP_MIN_HALF_SPAN: int = 600

_PULSES = ("incident", "transmitted", "reflected")
_ELASTIC_PULSES = ("incident", "transmitted")
_STATUS_RANK = {"fail": 0, "warn": 1, "pass": 2, "n/a": 3}
_CHECK_NUMBERS = range(1, 13)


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
        The analysis's applied ``(shift_t, shift_r)`` (the operator's
        where set, else the computed ones).
    computed_shifts : tuple of (int, int) or None
        The search's (computed) pair, which check 1 replays; ``None``:
        *shifts* are the computed pair, unless *shift_source* is
        ``"User"`` (the operator's shifts alone, nothing to replay).
    bounds_t, bounds_r : tuple of (int, int)
        The box of the one seeded search that replays them (the chosen
        run's pass box; a shift set by hand pinned to its value).
    k_linear, weights, front_threshold
        Alignment parameters.
    window_source, shift_source : str
        ``"User"`` (an operator's value is in effect: any pulse window;
        every applied shift) or ``"Computed"``.
    seed : int or None
        The chosen run's seed: check 1 replays the search with it on the
        bounds.
    stored_windows : dict or None
        Windows the record stores (check 1); ``None`` when there is no
        stored analysis to compare.
    detection : dict of str to DetectionReplay or None
        Parameters to replay detection with (check 1).
    incident_gauge_distance, transmitted_gauge_distance : float or None
        Gauge-to-specimen distances (m).
    incident_wave_speed, transmitted_wave_speed, striker_wave_speed : float or None
        Catalog bar wave speeds (m/s), never measured ones; the incident
        bar's is check 2's reference.
    striker_length : float or None
        Striker length (m).
    specimen_height : float or None
        Specimen height (m), for the 1-wave strain of check 11.
    equilibrium : mapping of str to float or None
        Stage-4 metric values by name (``FBC_Plateau``, ``CCC``,
        ``NRMSE``, ``SRCV``); for an elastic test, ``TC``.
    science_window : tuple of (int, int) or None
        Science window in the aligned frame (panel 3 only).
    rise_time_s : float or None
        Incident 10-85 % rise time; reported with its proposed front
        threshold.
    run_search : bool
        ``False`` skips the shift replay of check 1 (one seeded search)
        and the score map.
    strain_factors : tuple of (float, float) or None
        Volts-to-strain factors of the incident and transmission gauges,
        for the fitness's ``'toe'`` / ``'timing'`` terms and the v2
        estimators of checks 7 and 8 (``None``: volts for the fitness,
        checks 7 and 8 ``n/a``).
    search : mapping or None
        The search the analysis ran
        (:meth:`~dynamat.mechanical.shpb.core.pulse_alignment.EnsembleAlignment.to_dict`),
        reported as ``facts["alignment_search"]`` (its passes' spreads
        are the shift uncertainty).
    is_elastic : bool
        An elastic bar-on-bar test (incident and transmitted pulses
        only); see the module docstring for the checks it changes.
    loading_modulus_gpa, reference_modulus_gpa, yield_mpa : float or None
        Check 12: the 1-wave loading slope (GPa), the specimen material's
        ``dyn:hasElasticModulus`` (GPa) and the 0.2 % offset yield (MPa,
        reported beside them), from :func:`elastic_slope`.
    response_end : int or None
        The operator's end of the response (``dyn:hasResponseEndIndex``),
        an exclusive index on the aligned segment: check 11 reads the
        1-wave start up to it, panel 3 marks it.  ``None``: the whole
        segment.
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
    computed_shifts: tuple[int, int] | None = None
    seed: int | None = 1
    stored_windows: dict[str, tuple[int, int]] | None = None
    detection: dict[str, DetectionReplay] | None = None
    incident_gauge_distance: float | None = None
    transmitted_gauge_distance: float | None = None
    incident_wave_speed: float | None = None
    transmitted_wave_speed: float | None = None
    striker_length: float | None = None
    striker_wave_speed: float | None = None
    specimen_height: float | None = None
    equilibrium: Mapping[str, float] | None = None
    science_window: tuple[int, int] | None = None
    rise_time_s: float | None = None
    run_search: bool = True
    strain_factors: tuple[float, float] | None = None
    search: Mapping[str, Any] | None = None
    is_elastic: bool = False
    loading_modulus_gpa: float | None = None
    reference_modulus_gpa: float | None = None
    yield_mpa: float | None = None
    response_end: int | None = None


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
        Checks 1-12, in order.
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
    Run checks 1-12 on one analysis.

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
    arrivals = {}
    for pulse, seg in segments.items():
        arrival = segment_arrival(seg.data, seg.raw_start)
        if arrival is not None:
            arrivals[pulse] = arrival._asdict()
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
    if inputs.search is not None:
        report.facts["alignment_search"] = dict(inputs.search)
    strain = _strain_segments(inputs, segments)
    decision = _rules_v2(strain)
    if decision is not None:
        report.facts["rules_v2"] = decision.to_dict()
    if inputs.run_search:
        geometric = geometry.get("shifts")
        pulses = _pulses(inputs)
        if all(p in segments for p in pulses):
            inc, trs = segments["incident"].data, segments["transmitted"].data
            ctx["score_map"] = (_score_curve(inputs, aligner, inc, trs, geometric) if inputs.is_elastic
                                else _score_map(inputs, aligner, inc, trs, segments["reflected"].data, geometric))

    report.results = [
        _check_replay(inputs, signals, segments, aligner, report),
        _check_wave_speed(inputs, arrivals, segments),
        _check_transmitted_lag(inputs, geometry),
        _check_duration(inputs, arrivals),
        _check_containment(inputs, signals, segments),
        _check_scoring_region(inputs, segments, report),
        _check_shift_evidence(inputs, decision),
        _check_equilibrium_timing(inputs, strain, report),
        _check_equilibrium(inputs),
        _check_anchored_windows(inputs, signals, report),
        _check_front_threshold(inputs, segments, report),
        _check_elastic_slope(inputs),
    ]
    return report


def _strain_segments(inputs: CheckInputs, segments: dict[str, Segment]):
    """``(I, T, R)`` in positive-convention strain, or ``None`` (elastic, a missing segment or gauge)."""
    if inputs.is_elastic or not inputs.strain_factors or not all(p in segments for p in _PULSES):
        return None
    return D.to_positive_strain(segments["incident"].data, segments["transmitted"].data,
                                segments["reflected"].data, *inputs.strain_factors)


def _rules_v2(strain) -> D.AlignmentDecision | None:
    """The v2 estimate on the segments (checks 7 and 8), or ``None`` when it cannot be formed."""
    if strain is None:
        return None
    try:
        return D.align_v2(*strain)
    except (ValueError, IndexError) as exc:   # degenerate pulses: the estimators have no edge to fit
        logger.debug("v2 estimate unavailable: %s", exc)
        return None


def _check_replay(
    inputs: CheckInputs, signals: dict[str, np.ndarray], segments: dict[str, Segment],
    aligner: PulseAligner, report: CheckReport,
) -> CheckResult:
    """Check 1: the stored inputs reproduce the stored windows and shifts."""
    title = "Replay: windows and shifts from the stored inputs"
    parts = [_replay_windows(inputs, signals), _replay_shifts(inputs, segments, aligner, report)]
    ran = [part for part in parts if part[0] != "n/a"]
    detail = "; ".join(part[2] for part in parts)
    if not ran:
        return CheckResult(1, "replay", title, "n/a", detail=detail)
    status: Status = "fail" if any(part[0] == "fail" for part in ran) else "pass"
    return CheckResult(1, "replay", title, status, float(max(part[1] for part in ran)), "samples",
                       "0 samples", detail)


def _replay_windows(inputs: CheckInputs, signals: dict[str, np.ndarray]) -> tuple[str, float, str]:
    """``(status, worst sample gap, detail)`` of re-detecting the windows."""
    if inputs.window_source == _USER_SOURCE:
        return "n/a", 0.0, "the operator's windows are in effect (dc:source \"User\")"
    if not inputs.stored_windows or not inputs.detection:
        return "n/a", 0.0, "no stored windows to replay"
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
    return ("pass" if worst == 0 else "fail", float(min(worst, 10 ** 9)),
            "; ".join(notes) or "all windows reproduce exactly")


def _replay_shifts(
    inputs: CheckInputs, segments: dict[str, Segment], aligner: PulseAligner, report: CheckReport,
) -> tuple[str, float, str]:
    """``(status, worst sample gap, detail)`` of one seeded search on the stored box and seed."""
    computed = (inputs.computed_shifts if inputs.computed_shifts is not None
                else None if inputs.shift_source == _USER_SOURCE else inputs.shifts)
    if computed is None:
        return "n/a", 0.0, "no computed shifts to replay (the operator's alone, dc:source \"User\")"
    if not inputs.run_search:
        return "n/a", 0.0, "shift replay skipped"
    pulses = _pulses(inputs)
    if not all(p in segments for p in pulses) or inputs.seed is None:
        return "n/a", 0.0, "needs the segments and a seed"
    inc, trs = segments["incident"].data, segments["transmitted"].data
    ref = None if inputs.is_elastic else segments["reflected"].data
    replay = aligner.align_ensemble(inc, trs, ref, np.arange(len(inc), dtype=float), inputs.bounds_t,
                                    inputs.bounds_r, seed=int(inputs.seed), n_pass1=1, n_pass2=0)
    report.facts["shift_replay"] = list(replay.shifts)
    given = (int(computed[0]), 0 if inputs.is_elastic else int(computed[1]))
    gap = max(abs(replay.shift_t - given[0]), abs(replay.shift_r - given[1]))
    applied = tuple(int(v) for v in inputs.shifts)
    override = ("" if applied[:1 if inputs.is_elastic else 2] == given[:1 if inputs.is_elastic else 2]
                else f"; the operator's {applied if not inputs.is_elastic else applied[:1]} is applied")
    return ("pass" if gap == 0 else "fail", float(gap),
            f"seed {inputs.seed} on the stored box gives {replay.shifts}"
            + ("" if gap == 0 else f", computed {given}") + override)


def _wave_speed_band(bar_wave_speed: float | None) -> tuple[float, float, str]:
    """
    Check 2's band around a bar material's wave speed.

    Parameters
    ----------
    bar_wave_speed : float or None
        The incident bar material's ``dyn:hasWaveSpeed`` (m/s).

    Returns
    -------
    tuple of (float, float, str)
        Lower and upper limits (m/s) and the limits label: the fractions
        ``WAVE_SPEED_LOW_FRAC`` / ``WAVE_SPEED_HIGH_FRAC`` of the bar's
        speed, or ``WAVE_SPEED_MIN`` / ``WAVE_SPEED_MAX`` without one.
    """
    if not bar_wave_speed:
        return WAVE_SPEED_MIN, WAVE_SPEED_MAX, f"{WAVE_SPEED_MIN:.0f}-{WAVE_SPEED_MAX:.0f} m/s (no bar wave speed)"
    low = bar_wave_speed * (1.0 - WAVE_SPEED_LOW_FRAC)
    high = bar_wave_speed * (1.0 + WAVE_SPEED_HIGH_FRAC)
    return low, high, (f"{low:.0f}-{high:.0f} m/s (bar {bar_wave_speed:.0f} m/s "
                       f"-{WAVE_SPEED_LOW_FRAC:.1%} / +{WAVE_SPEED_HIGH_FRAC:.1%})")


def _check_wave_speed(inputs: CheckInputs, arrivals: dict[str, dict], segments: dict[str, Segment]) -> CheckResult:
    if inputs.is_elastic:
        return _check_elastic_wave_speed(inputs, arrivals, segments)
    title = "Incident -> reflected bar wave speed"
    low, high, limits = _wave_speed_band(inputs.incident_wave_speed)
    if not inputs.incident_gauge_distance or "reflected" not in arrivals or "incident" not in arrivals:
        return CheckResult(2, "wave_speed", title, "n/a", limits=limits,
                           detail="needs the incident gauge distance and both arrivals")
    lag = arrivals["reflected"]["front"] - arrivals["incident"]["front"]
    if lag <= 0:
        return CheckResult(2, "wave_speed", title, "fail", None, "m/s", limits,
                           "reflected front does not follow the incident front")
    speed = 2.0 * inputs.incident_gauge_distance / (lag * inputs.sampling_interval)
    status: Status = "pass" if low <= speed <= high else "fail"
    return CheckResult(2, "wave_speed", title, status, round(speed, 1), "m/s", limits,
                       f"2 x {inputs.incident_gauge_distance * 1e3:.1f} mm over {lag} samples")


def _check_elastic_wave_speed(
    inputs: CheckInputs, arrivals: dict[str, dict], segments: dict[str, Segment],
) -> CheckResult:
    """Check 2 of an elastic test: the wave crosses both gauges' distances to the bar interface."""
    title = "Incident -> transmitted bar wave speed (bar-on-bar)"
    low, high, limits = _wave_speed_band(inputs.incident_wave_speed)
    d_i, d_t = inputs.incident_gauge_distance, inputs.transmitted_gauge_distance
    if not d_i or not d_t or "transmitted" not in arrivals or "incident" not in arrivals:
        return CheckResult(2, "wave_speed", title, "n/a", limits=limits,
                           detail="needs both gauge distances and both arrivals")
    lag = arrivals["transmitted"]["front"] - arrivals["incident"]["front"]
    try:
        speed, _ = calculate_measured_wave_speed(
            segments["incident"].data, segments["incident"].raw_start,
            segments["transmitted"].data, segments["transmitted"].raw_start,
            d_incident=d_i, d_transmitted=d_t, sampling_interval=inputs.sampling_interval,
        )
    except ValueError:
        return CheckResult(2, "wave_speed", title, "fail", None, "m/s", limits,
                           "transmitted front does not follow the incident front")
    status: Status = "pass" if low <= speed <= high else "fail"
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


def _check_shift_evidence(inputs: CheckInputs, decision: D.AlignmentDecision | None) -> CheckResult:
    """Check 7: U (shifts set by hand vs the v2 estimate) or S (the v2 estimators agree)."""
    user = inputs.shift_source == _USER_SOURCE
    key, title = (("U", "Hand-set shifts vs the v2 estimate") if user
                  else ("S", "The v2 shift estimators agree"))
    if inputs.is_elastic:
        return CheckResult(7, key, title, "n/a", detail="the v2 estimators are three-pulse rules")
    if decision is None:
        return CheckResult(7, key, title, "n/a",
                           detail="needs the three segments and both gauges' volts-to-strain factors")
    verdict = (D.user_shift_verdict(tuple(inputs.shifts), decision.shifts) if user
               else D.spread_verdict(decision))
    return CheckResult(7, key, title, verdict.status, verdict.value, "samples", verdict.limits,
                       verdict.detail)


def _check_equilibrium_timing(inputs: CheckInputs, strain, report: CheckReport) -> CheckResult:
    """Check 8: E, the equilibrium timing on the rising edge at the chosen pair."""
    title = "Equilibrium timing (T + R vs I crossings)"
    if inputs.is_elastic:
        return CheckResult(8, "E", title, "n/a", detail="no reflected pulse")
    if strain is None:
        return CheckResult(8, "E", title, "n/a",
                           detail="needs the three segments and both gauges' volts-to-strain factors")
    rms = D.EquilibriumTiming(*strain)(int(inputs.shifts[0]), int(inputs.shifts[1]))
    report.facts["equilibrium_timing_rms"] = rms if np.isfinite(rms) else None
    verdict = D.equilibrium_timing_verdict(rms)
    return CheckResult(8, "E", title, verdict.status, verdict.value, "samples", verdict.limits,
                       verdict.detail)


def _check_equilibrium(inputs: CheckInputs) -> CheckResult:
    if inputs.is_elastic:
        title = "Bar-to-bar transmission coefficient band"
        limits = "TC within its trust-card band (0.95-1.05 pass, 0.90-1.10 acceptable)"
        key, metrics, missing = "transmission_coefficient", _ELASTIC_METRICS, "no transmission coefficient"
    else:
        title = "Stage-4 equilibrium bands (test descriptor)"
        limits = "FBC plateau, CCC, NRMSE, SRCV against their trust-card bands; never a failure"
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
    if inputs.is_elastic and any(t == "Failed" for _, t in tiers.values()):
        status: Status = "fail"          # a bar-on-bar calibration quantity
    elif any(t != "Pass" for _, t in tiers.values()):
        status = "warn"                  # a specimen test's equilibrium describes the test
    else:
        status = "pass"
    detail = ", ".join(f"{n} {v:.4g} ({t})" for n, (v, t) in tiers.items())
    worst = tiers.get("FBC_Plateau", next(iter(tiers.values())))[0]
    return CheckResult(9, key, title, status, worst, None, limits, detail)


def _check_front_threshold(inputs: CheckInputs, segments: dict[str, Segment], report: CheckReport) -> CheckResult:
    """Check 11: the toe strain at the chosen t = 0 threshold, and at the candidates (a descriptor)."""
    title = f"t = 0 threshold: 1-wave strain at {TOE_STRESS_FRACTION:.0%} of the peak stress"
    limits = f"<= {TOE_STRAIN_FLAG:.3f} (a descriptor: warn above, never a failure)"
    if inputs.is_elastic:
        return CheckResult(11, "front_threshold", title, "n/a", limits=limits, detail="no specimen")
    if not (inputs.specimen_height and inputs.incident_wave_speed and inputs.strain_factors
            and all(p in segments for p in _PULSES)):
        return CheckResult(11, "front_threshold", title, "n/a", limits=limits,
                           detail="needs the three segments, the specimen height, the bar wave speed "
                                  "and both gauges' volts-to-strain factors")
    aligned = PulseAligner.apply_shifts(segments["incident"].data, segments["transmitted"].data,
                                        segments["reflected"].data, *inputs.shifts)
    if inputs.response_end is not None:   # the response the operator kept, its peak included
        aligned = tuple(pulse[:inputs.response_end] for pulse in aligned)
    common = (inputs.incident_wave_speed, inputs.specimen_height, inputs.sampling_interval,
              inputs.strain_factors)
    chosen = toe_strain(*aligned, front_threshold=inputs.front_threshold,
                        bar_wave_speed=common[0], specimen_height=common[1],
                        sampling_interval=common[2], strain_factors=common[3])
    table = {f"{c:.2f}": toe_strain(*aligned, front_threshold=c, bar_wave_speed=common[0],
                                    specimen_height=common[1], sampling_interval=common[2],
                                    strain_factors=common[3])
             for c in FRONT_THRESHOLD_CANDIDATES}
    report.facts["front_threshold"] = {"chosen": float(inputs.front_threshold), "toe_strain": chosen,
                                       "stress_fraction": TOE_STRESS_FRACTION, "candidates": table}
    report.context["toe_curves"] = {
        th: _one_wave_start(*aligned, th, *common)
        for th in sorted({float(inputs.front_threshold), FRONT_THRESHOLD_CANDIDATES[0],
                          FRONT_THRESHOLD_CANDIDATES[-1]})}
    if chosen is None:
        return CheckResult(11, "front_threshold", title, "n/a", limits=limits, detail="no stress after t = 0")
    status: Status = "warn" if chosen > TOE_STRAIN_FLAG else "pass"
    span = [v for v in table.values() if v is not None]
    detail = (f"threshold {inputs.front_threshold:g}: toe strain {chosen:.4f}; candidates "
              f"{FRONT_THRESHOLD_CANDIDATES[0]:.2f}-{FRONT_THRESHOLD_CANDIDATES[-1]:.2f} give "
              f"{min(span):.4f}-{max(span):.4f}" if span else f"threshold {inputs.front_threshold:g}")
    return CheckResult(11, "front_threshold", title, status, round(chosen, 6), None, limits, detail)


def toe_strain(
    incident: np.ndarray,
    transmitted: np.ndarray,
    reflected: np.ndarray,
    *,
    front_threshold: float,
    bar_wave_speed: float,
    specimen_height: float,
    sampling_interval: float,
    strain_factors: tuple[float, float],
) -> float | None:
    """The 1-wave strain accumulated when the 1-wave stress first reaches a fraction of its peak.

    t = 0 at *front_threshold* (:meth:`PulseAligner.compute_aligned_time`),
    strain accumulated from there as the calculator does
    (``2 c |R| / h`` integrated from t = 0,
    :func:`~dynamat.mechanical.shpb.core.stress_strain._integrate_from_origin`),
    stress proportional to the transmitted strain; the strain is read where
    the stress first reaches :data:`TOE_STRESS_FRACTION` of its peak after
    t = 0.  A straight start reaches that level at a small strain (the
    yield near 0.2 %); a t = 0 set too early on the shaper's rise adds a
    strain "toe" first (the "exponential" start).  A stress already above
    zero at t = 0 is the pulse start, never judged here.

    Parameters
    ----------
    incident, transmitted, reflected : np.ndarray
        The **aligned** pulses (volts).
    front_threshold : float
        Fraction of peak |incident| that places t = 0.
    bar_wave_speed : float
        Incident bar wave speed (m/s).
    specimen_height : float
        Specimen height (m).
    sampling_interval : float
        Seconds per sample.
    strain_factors : tuple of (float, float)
        Volts-to-strain factors of the incident and transmission gauges.

    Returns
    -------
    float or None
        The toe strain; ``None`` without stress after t = 0.
    """
    start = _one_wave_start(incident, transmitted, reflected, front_threshold, bar_wave_speed,
                            specimen_height, sampling_interval, strain_factors)
    if start is None:
        return None
    strain, stress = start
    reached = int(np.flatnonzero(stress >= TOE_STRESS_FRACTION)[0])
    return float(strain[reached])


def _one_wave_start(incident, transmitted, reflected, front_threshold, bar_wave_speed, specimen_height,
                    sampling_interval, strain_factors) -> tuple[np.ndarray, np.ndarray] | None:
    """1-wave ``(strain, stress / peak stress)`` from t = 0 to the stress peak, or ``None``."""
    _, front = PulseAligner.compute_aligned_time(incident, 1.0, front_thresh=float(front_threshold))
    _, T, R = D.to_positive_strain(incident, transmitted, reflected, *strain_factors)
    time = (np.arange(len(R)) - front) * float(sampling_interval)
    strain = _integrate_from_origin(2.0 * float(bar_wave_speed) * np.abs(R) / float(specimen_height), time)
    stress = T[front:]
    if stress.size == 0 or not np.max(stress) > 0:
        return None
    peak = int(np.argmax(stress))
    return strain[front:front + peak + 1], stress[:peak + 1] / stress[peak]


@dataclass(frozen=True)
class ElasticSlope:
    """The 1-wave loading slope against the material's elastic modulus (check 12).

    Attributes
    ----------
    e_gpa : float or None
        The loading slope (GPa): the least-squares slope of the 1-wave
        curve between 10 % and 40 % of its peak stress.
    e_ref_gpa : float or None
        The specimen material's ``dyn:hasElasticModulus`` (GPa).
    yield_mpa : float or None
        The 0.2 % offset yield on that slope (MPa).
    ratio : float or None
        ``e_gpa / e_ref_gpa``.
    status : str
        ``"pass"`` / ``"warn"`` / ``"n/a"`` (:func:`elastic_slope_verdict`).
    note : str
        Why: within tolerance, stiffer, softer, or what is missing.
    """

    e_gpa: float | None
    e_ref_gpa: float | None
    yield_mpa: float | None
    ratio: float | None
    status: Status
    note: str


def elastic_slope_verdict(e_gpa: float | None, e_ref_gpa: float | None) -> tuple[Status, float | None, str]:
    """
    Check 12's rule: the loading slope against the reference modulus.

    Parameters
    ----------
    e_gpa : float or None
        The 1-wave loading slope (GPa).
    e_ref_gpa : float or None
        The material's ``dyn:hasElasticModulus`` (GPa).

    Returns
    -------
    tuple of (str, float or None, str)
        ``(status, ratio, note)``: ``warn`` when the slope is more than
        :data:`E_REFERENCE_TOLERANCE` above the reference (stiffer than
        the material), ``pass`` otherwise (a slope that far below is
        noted only), ``n/a`` without a slope or a reference.
    """
    if e_gpa is None:
        return "n/a", None, "no loading slope (the strain does not move over 10-40 % of the peak stress)"
    if not e_ref_gpa:
        return "n/a", None, "the material has no dyn:hasElasticModulus"
    ratio = float(e_gpa) / float(e_ref_gpa)
    if ratio > 1.0 + E_REFERENCE_TOLERANCE:
        return "warn", ratio, "stiffer than the material"
    if ratio < 1.0 - E_REFERENCE_TOLERANCE:
        return "pass", ratio, "softer than the material (usual on an SHPB loading branch)"
    return "pass", ratio, "agrees with the material"


def elastic_slope(state: Any, ontology_manager: OntologyManager) -> ElasticSlope:
    """
    The loading slope of an analysed specimen test against its material's modulus.

    The one computation behind check 12, the wizard's results page and
    the dashboard: the 1-wave curve of ``state.calculation_results_si``
    up to the operator's response end
    (:func:`~dynamat.mechanical.shpb.pipeline.response_results`)
    through :func:`~dynamat.mechanical.shpb.report.curve_results`, the
    reference from ``state.specimen_data``'s ``dyn:hasMaterial``
    (:func:`~dynamat.mechanical.shpb.report.reference_modulus_gpa`).

    Parameters
    ----------
    state : object
        The analysis state, after the calculation (``calculation_results_si``,
        ``specimen_data``, ``is_elastic``).
    ontology_manager : OntologyManager
        For the material lookup and unit conversion.

    Returns
    -------
    ElasticSlope
        ``n/a`` on an elastic test or before the calculation.
    """
    from dynamat.mechanical.shpb.pipeline import response_results  # lazy: io chain
    from dynamat.mechanical.shpb.report import curve_results, reference_modulus_gpa  # lazy: report imports checks

    if getattr(state, "is_elastic", False):
        return ElasticSlope(None, None, None, None, "n/a", "no specimen")
    results = response_results(state, si=True) if getattr(state, "calculation_results_si", None) else {}
    strain, stress = results.get("strain_1w"), results.get("stress_1w")
    if strain is None or stress is None:
        return ElasticSlope(None, None, None, None, "n/a", "no 1-wave curve")
    curve = curve_results(np.asarray(strain, dtype=float), np.asarray(stress, dtype=float), None, None, None)
    material = (getattr(state, "specimen_data", None) or {}).get(_DYN + "hasMaterial")
    e_ref = reference_modulus_gpa(str(material), ontology_manager) if material else None
    status, ratio, note = elastic_slope_verdict(curve["e_gpa"], e_ref)
    return ElasticSlope(curve["e_gpa"], e_ref, curve["yield_mpa"], ratio, status, note)


def _check_elastic_slope(inputs: CheckInputs) -> CheckResult:
    """Check 12: the 1-wave loading slope against the material's elastic modulus."""
    title = "Loading slope vs the material's elastic modulus"
    limits = (f"<= {1 + E_REFERENCE_TOLERANCE:.2f} x dyn:hasElasticModulus (warn above; "
              f"below {1 - E_REFERENCE_TOLERANCE:.2f} x noted, never flagged)")
    if inputs.is_elastic:
        return CheckResult(12, "elastic_slope", title, "n/a", limits=limits, detail="no specimen")
    status, ratio, note = elastic_slope_verdict(inputs.loading_modulus_gpa, inputs.reference_modulus_gpa)
    if ratio is None:
        return CheckResult(12, "elastic_slope", title, status, limits=limits, detail=note)
    detail = (f"E {inputs.loading_modulus_gpa:.1f} GPa vs {inputs.reference_modulus_gpa:.1f} GPa "
              f"({ratio:.2f} x): {note}")
    if inputs.yield_mpa is not None:
        detail += f"; 0.2 % offset yield {inputs.yield_mpa:.0f} MPa"
    return CheckResult(12, "elastic_slope", title, status, round(ratio, 4), "x E_ref", limits, detail)


def _check_anchored_windows(
    inputs: CheckInputs, signals: dict[str, np.ndarray], report: CheckReport,
) -> CheckResult:
    """Check 10: each detected window near the pulse-anchored (matched-filter) window."""
    title = "Windows near the pulse-anchored windows"
    if not (inputs.striker_length and inputs.striker_wave_speed and inputs.incident_gauge_distance
            and inputs.incident_wave_speed):
        return CheckResult(10, "anchored_windows", title, "n/a",
                           detail="needs the striker length and wave speed and the incident gauge geometry")
    pulse_points = D.striker_pulse_points(inputs.striker_length, inputs.striker_wave_speed,
                                          inputs.sampling_interval)
    limit = _ANCHOR_CENTRE_FRAC * pulse_points
    limits = f"centre within {limit:.0f} samples ({_ANCHOR_CENTRE_FRAC} pulse)"
    lag = inputs.incident_gauge_distance / inputs.incident_wave_speed / inputs.sampling_interval
    anchored, _ = D.anchored_windows(np.asarray(inputs.incident_signal, float),
                                     np.asarray(inputs.transmitted_signal, float), pulse_points,
                                     lag, None if inputs.is_elastic else 2.0 * lag)
    report.facts["anchored_windows"] = {p: list(w) for p, w in anchored.items()}
    gaps, notes = {}, []
    for pulse in _pulses(inputs):
        window, anchor = inputs.windows.get(pulse), anchored.get(pulse)
        if window is None or anchor is None:
            notes.append(f"{pulse}: no {'window' if window is None else 'anchored window'}")
            continue
        gaps[pulse] = abs((window[0] + window[1]) / 2 - (anchor[0] + anchor[1]) / 2)
        if gaps[pulse] > limit:
            notes.append(f"{pulse}: centre {gaps[pulse]:.0f} samples from the anchored {tuple(anchor)}")
    if not gaps:
        return CheckResult(10, "anchored_windows", title, "n/a", limits=limits, detail="; ".join(notes))
    status: Status = "warn" if any(g > limit for g in gaps.values()) else "pass"
    return CheckResult(10, "anchored_windows", title, status, round(max(gaps.values()), 1), "samples",
                       limits, "; ".join(notes) or "every window sits on its anchored pulse")


# ============================================================================
# Measurement helpers
# ============================================================================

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
    search: Mapping[str, Any] | None = None,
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
    on ``TC``), ``calculation_results_si`` and ``specimen_data`` (check
    12, :func:`elastic_slope`).  Lengths and speeds are converted to SI
    through the ontology's ``dyn:hasUnit``.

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
    search : mapping or None, optional
        As :attr:`CheckInputs.search`.

    Returns
    -------
    CheckInputs
    """
    from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_SEARCH_SEED
    from dynamat.mechanical.shpb.io import shift_search
    from dynamat.mechanical.shpb.pipeline import (  # lazy: io chain
        alignment_weights, resolve_raw_column, response_end, strain_factors,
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
    window_source = "User" if getattr(state, "user_windows", None) else "Computed"

    eq = getattr(state, "equipment_properties", None) or {}

    def si(value, prop):
        number = extract_numeric_value(value)
        return to_si(float(number), prop) if number else None

    inc_bar, trs_bar, striker = eq.get("incident_bar", {}), eq.get("transmission_bar", {}), eq.get("striker_bar", {})
    inc_gauge, trs_gauge = eq.get("incident_gauge", {}), eq.get("transmission_gauge", {})

    weights = alignment_weights(align)
    # The applied shifts and the one seeded search that replays them (the
    # record's last pass box and chosen seed; a legacy record's stored box
    # and seed), from state.shift_search (io.shift_search).
    record = getattr(state, "shift_search", None)
    replay_t, replay_r, replay_seed = (0, 0), (0, 0), DEFAULT_SEARCH_SEED
    if record is not None:
        replay_t, replay_r, stored_seed = shift_search.replay_inputs(record, align, is_elastic=is_elastic)
        replay_seed = DEFAULT_SEARCH_SEED if stored_seed is None else stored_seed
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
    slope = elastic_slope(state, ontology_manager)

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
        shifts=record.applied if record is not None else (0, 0),
        computed_shifts=(record.shifts if record is not None and "Computed" in (record.source_t, record.source_r)
                         else None),
        bounds_t=replay_t,
        bounds_r=replay_r,
        k_linear=float(num(align, "hasKLinear", 0.35)),
        weights=weights,
        front_threshold=float(num(align, "hasFrontThreshold", DEFAULT_FRONT_THRESHOLD)),
        window_source=window_source,
        shift_source=record.source(is_elastic) if record is not None else "Computed",
        seed=replay_seed,
        stored_windows=stored_windows,
        detection=detection or None,
        incident_gauge_distance=si(inc_gauge.get("distance_from_specimen"), "dyn:hasDistanceFromSpecimen"),
        transmitted_gauge_distance=si(trs_gauge.get("distance_from_specimen"), "dyn:hasDistanceFromSpecimen"),
        incident_wave_speed=si(inc_bar.get("wave_speed"), "dyn:hasWaveSpeed"),
        transmitted_wave_speed=si(trs_bar.get("wave_speed"), "dyn:hasWaveSpeed"),
        striker_length=si(striker.get("length"), "dyn:hasOriginalLength"),
        striker_wave_speed=si(striker.get("wave_speed"), "dyn:hasWaveSpeed"),
        specimen_height=si((getattr(state, "specimen_data", None) or {}).get(_DYN + "hasOriginalHeight"),
                           "dyn:hasOriginalHeight"),
        equilibrium=equilibrium,
        science_window=(science.start_idx, science.end_idx) if science is not None else None,
        rise_time_s=rise,
        run_search=run_search,
        strain_factors=strain_factors(eq),
        search=search,
        is_elastic=is_elastic,
        loading_modulus_gpa=slope.e_gpa,
        reference_modulus_gpa=slope.e_ref_gpa,
        yield_mpa=slope.yield_mpa,
        response_end=response_end(state),
    )


def _polarity(value: Any) -> str:
    return "tensile" if "tensile" in str(value or "").lower() else "compressive"


def _k_trials(value: Any) -> tuple[float, ...]:
    parts = [p.strip() for p in str(value or "6000,4000,2000").replace(";", ",").split(",")]
    return tuple(float(p) for p in parts if p)


def _int_or_none(value: Any) -> int | None:
    return int(value) if value is not None else None


# ============================================================================
# Diagnostics: JSON, 6-panel PNG, batch HTML
# ============================================================================

def write_diagnostics(report: CheckReport, out_dir: Path | str) -> dict[str, Path]:
    """
    Write a report's JSON and its 6-panel diagnostic PNG.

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
    """The 6-panel figure (Agg canvas: no pyplot, no global backend)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ctx = report.context
    inputs: CheckInputs = ctx["inputs"]
    dt_us = inputs.sampling_interval * 1e6
    fig = Figure(figsize=(14, 14), dpi=100)
    FigureCanvasAgg(fig)
    axes = fig.subplots(3, 2)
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
        if inputs.response_end is not None:
            ax.axvline((inputs.response_end - front) * dt_us, color="tab:purple", lw=1.0,
                       label=f"response end ({inputs.response_end})")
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

    # 5. Start of the 1-wave stress-strain curve at the chosen and the extreme thresholds
    ax = axes[2, 0]
    curves = ctx.get("toe_curves") or {}
    for th, curve in curves.items():
        if curve is None:
            continue
        strain, stress = curve
        chosen = th == float(inputs.front_threshold)
        ax.plot(strain * 100.0, stress, lw=1.4 if chosen else 0.8, ls="-" if chosen else "--",
                label=f"t = 0 at {th:g}" + (" (chosen)" if chosen else ""))
    if curves:
        ax.axhline(TOE_STRESS_FRACTION, color="gray", lw=0.6, ls=":")
        ax.axvline(TOE_STRAIN_FLAG * 100.0, color="tab:red", lw=0.6, ls=":", label="flag")
        ax.set_xlim(0, max(3 * TOE_STRAIN_FLAG * 100.0, 0.5))
        ax.legend(fontsize=7)
    else:
        ax.text(0.5, 0.5, "no 1-wave start", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(f"Start of the 1-wave curve (stress / peak; toe at {TOE_STRESS_FRACTION:.0%})", fontsize=9)
    ax.set_xlabel("1-wave strain (%)")
    ax.set_ylabel("stress / peak")

    # 6. The candidate thresholds' toe strains
    ax = axes[2, 1]
    ax.axis("off")
    descriptor = report.facts.get("front_threshold")
    if descriptor:
        lines = [f"t = 0 threshold -> toe strain (%) at {TOE_STRESS_FRACTION:.0%} of the peak stress", ""]
        for th, value in descriptor["candidates"].items():
            mark = "  <- chosen" if abs(float(th) - descriptor["chosen"]) < 1e-9 else ""
            lines.append(f"  {th}   {'-' if value is None else f'{value * 100:.3f}'}{mark}")
        if descriptor["chosen"] not in [float(t) for t in descriptor["candidates"]]:
            chosen_toe = descriptor["toe_strain"]
            lines.append(f"  {descriptor['chosen']:g} (chosen)   "
                         + ("-" if chosen_toe is None else f"{chosen_toe * 100:.3f}"))
        lines += ["", f"flag above {TOE_STRAIN_FLAG * 100:.1f} % (a descriptor, never a failure)"]
        ax.text(0.02, 0.98, "\n".join(lines), va="top", family="monospace", fontsize=8, transform=ax.transAxes)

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
    numbers = _CHECK_NUMBERS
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
    1: "Replay: stored inputs give the stored windows and shifts",
    2: (f"Incident -> reflected bar wave speed within -{WAVE_SPEED_LOW_FRAC:.1%} / +{WAVE_SPEED_HIGH_FRAC:.1%} "
        "of the bar material's"),
    3: f"Incident -> transmitted lag within +/-{LAG_TOLERANCE_SAMPLES} samples of geometry",
    4: f"Incident 50 % width / (2L/C) in {DURATION_RATIO_MIN}-{DURATION_RATIO_MAX}",
    5: f"Lobe margin >= {LOBE_MARGIN_MIN} samples, dropped energy < {DROPPED_ENERGY_MAX:.1%}",
    6: f"Scoring region >= {SCORING_REGION_MIN} samples",
    7: (f"Shift evidence: U (hand-set vs v2, pass <= {D.U_PASS}) / S (v2 spread <= {D.ASK_T_SPREAD}, "
        f"R disagreement <= {D.ASK_R_DISAGREE})"),
    8: f"Equilibrium timing RMS: pass <= {D.E_PASS:.0f}, warn <= {D.E_WARN:.0f} samples",
    9: "Stage-4 equilibrium bands (test descriptor, never a failure)",
    10: f"Windows within {_ANCHOR_CENTRE_FRAC} pulse of the pulse-anchored windows",
    11: f"t = 0 threshold: toe strain at {TOE_STRESS_FRACTION:.0%} of the peak stress <= {TOE_STRAIN_FLAG} "
        "(descriptor)",
}
