"""
The headless SHPB run dashboard: one row file per analysed test, one page per report directory.

Role
----
Every ``dynamat shpb analyze --report-dir DIR`` (dry run or ``--apply``)
leaves, beside the acceptance checks' JSON and 6-panel PNG
(:func:`~dynamat.mechanical.shpb.checks.write_diagnostics`), a **row
file** ``DIR/<test>_row.json`` (:func:`build_row`, :func:`write_row`),
then rebuilds the directory's dashboard from every row file there
(:func:`rebuild_dashboard`):

- ``DIR/runs.csv`` -- one flat record per test (:func:`table_records`,
  :data:`CSV_COLUMNS`): identity, run status, detection, alignment,
  session consistency, equilibrium, results, the checks string and the
  flags that fired.  For spreadsheets and scripts.
- ``DIR/run_data.json`` -- the page's data (:func:`dashboard_data`, the
  :class:`RunDashboard` contract, schema :data:`SCHEMA`): the run, its
  sessions, and per test the identity, gauges, detection, alignment,
  equilibrium, results, checks, tiered flags and thinned curves.
- ``DIR/index.html`` -- the page: the packaged template
  ``templates/run_dashboard.html`` (:func:`page_template`) with the same
  data injected into its ``<script type="application/json"
  id="run-data">`` element (:func:`render_page`).  The template renders
  every run; only the data changes.  It draws the stress-strain curves
  and the session shift strips as inline SVG, and links each test's
  6-panel diagnostic PNG by its file name beside ``index.html``.
- ``DIR/report.json`` -- the directory's title, subtitle and creation
  time (:func:`write_report_info`), so every later rebuild into the
  directory keeps them (``dynamat shpb analyze --report-title``).

One file per test, so parallel runs into the same directory never race
on a shared row; each rebuild reads whatever rows exist and replaces the
CSV, the data and the page atomically.  No reference run is needed: the
session (the tests of this directory that share the test date, the
incident and transmission bars and the striker bar) is the reference for
the session and equilibrium flags.

Flags
-----
Each flag rule is a module constant: :data:`BOUND_NEAR_FRACTION`,
:data:`ENSEMBLE_STD_MAX`, :data:`MIN_AGREEING_MEMBERS`,
:data:`SESSION_MAD_LIMIT` (with :data:`SESSION_MIN_TESTS` and the MAD
floors), :data:`STRIKER_VELOCITY_TOLERANCE`, and two limits that live with
the checks: the toe strain of check 11
(:data:`~dynamat.mechanical.shpb.checks.TOE_STRAIN_FLAG`) and the E tolerance
of check 12 (:data:`~dynamat.mechanical.shpb.checks.E_REFERENCE_TOLERANCE`).  Every flag
carries a tier (:data:`FLAG_TIERS`): ``action`` (the run failed or asked,
a window is cut), ``review`` (a judgement call: a searched shift on its
bound, a loose or split ensemble, off the session, the toe, a failed check),
``info`` (E against the reference, default detection parameters, the
striker velocity off the session's: the lab's velocity readings are not
that precise (ruled 2026-10-23); shown, never counted) and ``known`` (a failed check a :data:`KNOWN_ISSUES` rule
explains by the test's strain gauges).

Ontology Terms
--------------
None written.  Read from the analysis state (:func:`analysis_summary`):
``dyn:hasTestDate``, ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar``
/ ``dyn:hasStrikerBar``, ``dyn:hasStrikerVelocity``, ``dyn:hasPulseShaper``,
``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` (the
state's gauge mapping first), ``dyn:hasFrontThreshold``,
``dyn:hasKLinear``; the specimen's ``dyn:hasMaterial`` and that
material's ``dyn:hasElasticModulus`` (the reference of E/ref).  The
ensemble spread and member agreement are reported here only: they are
not stored on the record.

Related Modules
---------------
- :mod:`dynamat.services.shpb_tests` -- writes a row on every analysis
  with a report directory (:func:`update_dashboard`)
- :mod:`dynamat.services.shpb_cli` -- ``--report-dir`` /
  ``--report-title`` / ``--report-subtitle``
- :mod:`dynamat.mechanical.shpb.checks` -- the checks, check 8's timing
  RMS, check 11's toe strain, the 6-panel diagnostic linked
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- the ensemble
  settings in the footer (``ENSEMBLE_PASS1_RUNS`` / ``_PASS2_RUNS``,
  ``DE_POPSIZE``, ``MEMBER_AGREEMENT_SAMPLES``)
- :mod:`dynamat.mechanical.shpb.pipeline` -- the state read by
  :func:`analysis_summary`

Notes
-----
**Results** are computed here from the 1-wave curve, for review only:
E is the least-squares slope of the loading branch between
:data:`_E_FIT_LOW` and :data:`_E_FIT_HIGH` of the peak stress (none when
the 1-wave strain does not move over that branch, e.g. it starts only
after the stress has risen: check 11's toe); the 0.2 %
offset yield is the first stress after that branch below the offset line;
the plateau strain rate and the flow stress are medians over the trust
card's science window (else where the strain rate exceeds half its
peak); the 1w-3w RMS is the RMS of the two stress curves' difference
over the same window, in % of the 1-wave peak.  E/ref is an ``info``
flag either way (+/- the check-12 tolerance); a slope stiffer than the
material is check 12's warning, so it also counts through the checks.

**The page** is one local file plus the diagnostic PNGs beside it:
inline CSS and JavaScript, the fonts from Google Fonts when online
(system fallbacks otherwise).  Verdicts (approve / reject / revisit) and
notes are kept in the browser's ``localStorage`` (every access in
try/catch; without storage they last while the page is open), keyed by
the directory's title and creation time; *Copy verdicts CSV* gives
``test, verdict, T, R, source, flags, note``.

**The bound flag judges the search, not the operator.**  A record can
apply the operator's shift beside the search's computed one (2026-10-19);
the box bounds the search, so the distance to a bound is the computed
shift's (``computed_shifts`` in the row, else the applied pair).  Until
2026-10-20 it was the applied shift's, which flagged every operator shift
outside the box (82 false flags on the 95-record migration).  The page
shows the computed pair beside an operator's and draws the box track on
it; the session deviation stays on the applied pair.

**Row versions**: :data:`ROW_VERSION` 2 (2026-10-16) adds the gauges to
the summary and the checks' unit and limits, and drops the thumbnail;
version 1 rows (2026-10-15) still read (:data:`_READ_ROW_VERSIONS`),
their gauges unknown, so no known-issue rule can match them.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import numpy as np

from dynamat.file_moves import replace_when_free

from .checks import E_REFERENCE_TOLERANCE, TOE_STRAIN_FLAG

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"

ROW_SUFFIX = "_row.json"
INDEX_FILE = "index.html"
CSV_FILE = "runs.csv"
DATA_FILE = "run_data.json"
INFO_FILE = "report.json"
#: Schema of a row file written now.
ROW_VERSION = 2
# Row versions the rebuild reads; another version is skipped.  v1 rows lack the gauges.
_READ_ROW_VERSIONS = frozenset({1, 2})
#: Schema of ``run_data.json`` (:class:`RunDashboard`), shown in the page footer.
SCHEMA = "dynamat.shpb.run-dashboard/2"
#: What made the run (``run.kind``).
RUN_KIND = "shpb-analyze"

# The page template, package data of dynamat.mechanical.shpb (pyproject package-data).
_TEMPLATE_DIR = "templates"
_TEMPLATE_FILE = "run_dashboard.html"
# The template's placeholder for the JSON data, inside <script type="application/json" id="run-data">.
_DATA_PLACEHOLDER = "/*__RUN_DATA__*/null"

# --- Curves stored in a row (the page's stress-strain charts): points per curve ---
_CURVE_POINTS = 300
# A curve is kept from the first to the last sample above this fraction of its peak.
_CURVE_EDGE_FRAC = 0.02
# The page keeps every n-th stored curve point (300 -> 150: plenty for an SVG line).
_PAGE_CURVE_STEP = 2
# Decimal places of a page curve value (strain in %, stress in MPa).
_PAGE_CURVE_DECIMALS = 5

# --- Results from the 1-wave curve ---
# E: least-squares slope of the loading branch between these fractions of the peak stress.
_E_FIT_LOW = 0.10
_E_FIT_HIGH = 0.40
# Fewer loading-branch samples than this between the two fractions: no E.
_E_FIT_MIN_POINTS = 10
# The 0.2 % offset of the yield line.
_YIELD_OFFSET = 0.002
# Without a science window the plateau is where the strain rate exceeds this fraction of its peak.
_PLATEAU_RATE_FRAC = 0.5

# --- Flag rules ---
#: A searched shift within this fraction of its box's half-width of a bound sits on it.
BOUND_NEAR_FRACTION = 0.10
#: A pass-2 ensemble standard deviation above this (samples, either axis) is a loose search.
ENSEMBLE_STD_MAX = 50.0
#: Fewer pass-2 members than this agreeing with the chosen pair (of 5): the seeds split.
MIN_AGREEING_MEMBERS = 4
#: A value further than this many MADs from its session median is off the session.
SESSION_MAD_LIMIT = 3.0
#: Sessions smaller than this are not judged (a median of two is no reference).
SESSION_MIN_TESTS = 3
# MAD scaled to a standard deviation for normal data (Leys et al. 2013, "3 MAD").
_MAD_SCALE = 1.4826
# MAD floors, so a tight session does not flag a trivial gap: shifts and timing RMS in
# samples (12.5 ns), FBC dimensionless, 1w-3w RMS in % of the peak stress.
_SHIFT_MAD_FLOOR = 10.0
_TIMING_MAD_FLOOR = 10.0
_FBC_MAD_FLOOR = 0.02
_RMS13_MAD_FLOOR = 1.0
#: A striker velocity further than this fraction from the session median is another shot setup.
STRIKER_VELOCITY_TOLERANCE = 0.10

# --- Flag tiers ---
Tier = Literal["action", "review", "known", "info"]
#: Flag key -> tier.  action: the run did not finish or a window is cut; review: a judgement
#: call; info: shown, never counted as attention.  A failed check (``check_<n>``) is
#: :data:`CHECK_FLAG_TIER` unless a :data:`KNOWN_ISSUES` rule explains it (``known``).
FLAG_TIERS: dict[str, Tier] = {
    "status": "action", "start_incident": "action", "start_transmitted": "action",
    "start_reflected": "action",
    "bound_dist_t_pct": "review", "bound_dist_r_pct": "review",
    "ensemble_std_t": "review", "ensemble_std_r": "review", "member_agreement": "review",
    "session_dev_t_mad": "review", "session_dev_r_mad": "review", "fbc": "review",
    "timing_rms": "review", "rms_1w_3w_pct": "review", "toe_strain_pct": "review",
    "e_over_ref": "info", "detection_source": "info", "striker_velocity_m_s": "info",
}
#: The tier of a failed acceptance check no known-issue rule explains.
CHECK_FLAG_TIER: Tier = "review"
#: Flag key -> the chip label on the page (a failed check: ``Check <n>``).
FLAG_LABELS: dict[str, str] = {
    "status": "Run", "start_incident": "Window cut", "start_transmitted": "Window cut",
    "start_reflected": "Window cut", "striker_velocity_m_s": "Striker",
    "bound_dist_t_pct": "On bound", "bound_dist_r_pct": "On bound",
    "ensemble_std_t": "Loose search", "ensemble_std_r": "Loose search", "member_agreement": "Seeds split",
    "session_dev_t_mad": "Session outlier", "session_dev_r_mad": "Session outlier",
    "fbc": "Equilibrium", "timing_rms": "Equilibrium", "rms_1w_3w_pct": "Equilibrium",
    "toe_strain_pct": "Toe", "e_over_ref": "E vs reference", "detection_source": "Default detection",
}

GaugeRole = Literal["incident", "transmission"]


@dataclass(frozen=True)
class KnownIssue:
    """
    A failed acceptance check explained by the test's strain gauge: its flag shows as ``known``.

    Attributes
    ----------
    check : int
        The check number (1-12).
    gauge_role : {"incident", "transmission"}
        Which of the test's gauges the rule reads.
    gauge : str
        The ``dyn:StrainGauge`` local name that explains the failure.
    text : str
        The explanation, shown on the page (``run.known_issues``).
    """

    check: int
    gauge_role: GaugeRole
    gauge: str
    text: str

    def explains(self, check: int, gauges: Mapping[str, str | None]) -> bool:
        """Whether this rule explains *check* failing on a test with *gauges* (role -> local name)."""
        return check == self.check and gauges.get(self.gauge_role) == self.gauge


#: The known-issue rules; add one per explained, accepted failure.
KNOWN_ISSUES: tuple[KnownIssue, ...] = (
    # StrainGauge_SHPB_002's catalog distance does not match its timing (checks.LAG_TOLERANCE_SAMPLES).
    KnownIssue(3, "transmission", "StrainGauge_SHPB_002",
               "Check 3 fails on every test whose transmission gauge is StrainGauge_SHPB_002 "
               "(legacy gauge position); see the legacy strain-gauge note."),
)

_STATUS_ORDER = ("saved", "dry-run", "asked", "failed")
_CHECK_CHARS = {"pass": "P", "warn": "W", "fail": "F", "n/a": "-"}

#: Every ``runs.csv`` column, in order (identity, run, detection, alignment, session,
#: equilibrium, results, checks, then the context columns).
CSV_COLUMNS: tuple[str, ...] = (
    "test_id", "specimen_id", "material", "session", "striker_length_mm", "striker_velocity_m_s",
    "pulse_shaper",
    "status", "elapsed_s",
    "start_incident", "start_transmitted", "start_reflected", "detection_source", "amp_t_over_i",
    "amp_r_over_i",
    "shift_t", "shift_r", "bounds_t", "bounds_r", "bound_dist_t_pct", "bound_dist_r_pct",
    "ensemble_std_t", "ensemble_std_r", "member_agreement", "seed", "front_threshold", "response_end",
    "shift_source",
    "session_dev_t", "session_dev_t_mad", "session_dev_r", "session_dev_r_mad",
    "fbc", "timing_rms", "rms_1w_3w_pct",
    "e_gpa", "e_over_ref", "yield_mpa", "peak_stress_mpa", "max_strain_pct", "plateau_strain_rate",
    "toe_strain_pct",
    "checks",
    "run_at", "mode", "code_sha", "rules_version", "test_date", "incident_bar", "transmission_bar",
    "striker_bar", "incident_gauge", "transmission_gauge", "window_source", "search_region",
    "stored_shift_t", "stored_shift_r", "computed_shift_t", "computed_shift_r",
    "e_ref_gpa", "flow_stress_mpa", "diagnostic_png", "errors",
    "flags",
)


# ============================================================================
# The data contract (run_data.json)
# ============================================================================

class EnsembleSettings(TypedDict):
    """The alignment search's settings (``pulse_alignment``)."""

    pass1_runs: int
    pass2_runs: int
    popsize: int
    agreement_samples: int


class MethodInfo(TypedDict):
    """The alignment method of the run (the first analysed row's)."""

    weights: dict[str, float] | None
    ensemble: EnsembleSettings | None
    k_linear: float | None


class Thresholds(TypedDict):
    """The flag rules' thresholds, as the page's footer prints them."""

    bound_near_fraction: float
    ensemble_std_max: float
    min_agreeing_members: int
    session_mad_limit: float
    session_min_tests: int
    striker_velocity_tolerance: float
    e_reference_tolerance: float
    toe_strain_flag: float


class RunInfo(TypedDict):
    """
    The run: what made it, when, with which code and rules, how it ended.

    ``created`` is the report directory's creation time (``report.json``),
    stable across rebuilds (the page keys its stored verdicts on it);
    ``dates`` the distinct days of the rows' ``run_at``; ``status`` the
    count per run status; ``known_issues`` the texts of the
    :data:`KNOWN_ISSUES` rules that matched a test of the run.
    """

    title: str
    subtitle: str | None
    kind: str
    created: str | None
    dates: list[str]
    code_sha: list[str]
    rules_version: list[str]
    status: dict[str, int]
    elapsed_s: float
    method: MethodInfo
    thresholds: Thresholds
    known_issues: list[str]


class RunSession(TypedDict):
    """
    One session: the tests sharing date, bars and striker (``S1``, ``S2``, ... in date order).

    ``judged`` is whether the session has :data:`SESSION_MIN_TESTS` tests,
    the size its MAD flags need; ``tests`` the test IDs in shot order.
    """

    id: str
    key: str
    date: str | None
    incident_bar: str | None
    transmission_bar: str | None
    striker_bar: str | None
    striker_length_mm: float | None
    tests: list[str]
    shapers: list[str]
    materials: list[str]
    velocity_range: list[float] | None
    judged: bool


class Gauges(TypedDict):
    """The test's strain gauges (``dyn:StrainGauge`` local names; ``None`` when unknown)."""

    incident: str | None
    transmission: str | None


class Detection(TypedDict):
    """Windows (pulse -> [start, end]), parameter source per pulse, t = 0 threshold, response end, peak ratios.

    ``response_end`` is the operator's ``dyn:hasResponseEndIndex`` (an
    exclusive index on the aligned segment; ``None``: the whole segment).
    """

    windows: dict[str, list[int]] | None
    source: dict[str, str] | None
    window_source: str | None
    front_threshold: float | None
    response_end: int | None
    amp_t_over_i: float | None
    amp_r_over_i: float | str | None


class Alignment(TypedDict):
    """
    The shifts, their search box and source, the ensemble and the session deviation.

    ``ensemble_std`` / ``agreement`` are pass 2's std (T, R) and
    ``(agreeing, members)``; ``ensemble_note`` says why there are none
    (``n/a (User)`` / ``n/a (replay)`` / ``n/a (asked)``);
    ``session_dev`` / ``session_dev_mad`` are T and R minus the session
    median, in samples and scaled MADs (``None``: not judged).
    ``shifts`` is the applied pair (the operator's where set);
    ``computed_shifts`` the search's pair beside it (``None``: no
    search result), the shift the box and the bound flag judge.
    """

    shifts: list[int] | None
    computed_shifts: list[int] | None
    bounds: list[list[int]]
    stored_shifts: list[int] | None
    source: str
    search_region: str | None
    seed: int | None
    ensemble_note: str | None
    ensemble_std: list[float] | None
    agreement: list[int] | None
    session_dev: list[float | str | None]
    session_dev_mad: list[float | str | None]


class Equilibrium(TypedDict):
    """FBC over the plateau, check 8's timing RMS (samples), the 1w-3w stress RMS (% of peak)."""

    fbc: float | None
    timing_rms: float | None
    rms_1w_3w_pct: float | None


class Results(TypedDict):
    """The 1-wave review numbers (:func:`curve_results`), the reference modulus, check 11's toe."""

    e_gpa: float | None
    e_ref_gpa: float | None
    yield_mpa: float | None
    peak_stress_mpa: float | None
    flow_stress_mpa: float | None
    max_strain_pct: float | None
    plateau_strain_rate: float | None
    toe_strain_pct: float | None


class CheckEntry(TypedDict):
    """One acceptance check as the row stores it (v1 rows: no ``unit`` / ``limits``)."""

    number: int
    title: str
    status: str
    value: float | None
    unit: str | None
    limits: str | None
    detail: str | None


class Flag(TypedDict):
    """One flag: the rule (``key``), its :data:`Tier`, the chip ``label`` and the reason ``text``."""

    key: str
    tier: Tier
    label: str
    text: str


class Curves(TypedDict):
    """The 1-wave and 3-wave stress-strain curves, thinned: strain in %, stress in MPa."""

    strain_1w: list[float | None]
    stress_1w: list[float | None]
    strain_3w: list[float | None]
    stress_3w: list[float | None]


class RunTest(TypedDict):
    """
    One test as the page shows it.

    ``session`` is the :class:`RunSession` ``id``; ``diagnostic`` the
    6-panel PNG's link relative to ``index.html`` (``None`` when none was
    written).
    """

    id: str
    specimen: str
    material: str
    session: str
    status: str
    mode: str | None
    elastic: bool
    elapsed_s: float | None
    striker_velocity_m_s: float | None
    pulse_shaper: str
    gauges: Gauges
    detection: Detection
    alignment: Alignment
    equilibrium: Equilibrium
    results: Results
    checks: list[CheckEntry]
    flags: list[Flag]
    curves: Curves
    diagnostic: str | None
    errors: list[str]


class RunDashboard(TypedDict):
    """``run_data.json``: the page's whole input (schema :data:`SCHEMA`)."""

    schema: str
    run: RunInfo
    sessions: list[RunSession]
    tests: list[RunTest]


class ReportInfo(TypedDict, total=False):
    """``report.json``: the directory's title, subtitle and creation time."""

    title: str | None
    subtitle: str | None
    created: str


# ============================================================================
# From the analysis: the summary the service puts on its result
# ============================================================================

def analysis_summary(state: Any, ontology_manager: OntologyManager) -> dict[str, Any]:
    """
    The dashboard's view of one analysis state: identity, gauges, settings, results, curves.

    Parameters
    ----------
    state : AnalysisState
        After :func:`~dynamat.mechanical.shpb.pipeline.evaluate_metrics`
        (the curves in ``calculation_results_si``, the science window on
        ``metrics_result``).
    ontology_manager : OntologyManager
        For the material's reference modulus.

    Returns
    -------
    dict
        JSON-ready: ``test_date``, the bar / striker / shaper local names,
        ``incident_gauge`` / ``transmission_gauge`` (the state's gauge
        mapping, else the conditions' ``dyn:hasIncidentStrainGauge`` /
        ``dyn:hasTransmissionStrainGauge``), ``striker_length_mm``,
        ``striker_velocity_m_s``, ``material``, ``n_samples``,
        ``amp_t_over_i`` / ``amp_r_over_i``, ``weights``, ``k_linear``,
        ``front_threshold``, ``response_end`` (the operator's end of the
        response; the peak ratios, the results and the curves are read
        up to it), the results (``e_gpa``, ``e_ref_gpa``,
        ``yield_mpa``, ``peak_stress_mpa``, ``max_strain``,
        ``plateau_strain_rate``, ``flow_stress_mpa``, ``rms_1w_3w_pct``,
        ``fbc``) and ``curves`` (the stress-strain curves downsampled to
        :data:`_CURVE_POINTS`).  Missing inputs give ``None`` values,
        never an error.
    """
    from dynamat.mechanical.shpb.pipeline import alignment_weights, form_number, response_end, response_results
    from dynamat.ontology.query import extract_numeric_value

    conditions = state.equipment_form_data or {}
    align = state.alignment_form_data or {}
    equipment = state.equipment_properties or {}
    specimen = state.specimen_data or {}
    gauges = getattr(state, "gauge_mapping", None) or {}
    material = specimen.get(_DYN + "hasMaterial")
    out: dict[str, Any] = {
        "test_date": str(conditions.get(_DYN + "hasTestDate") or "")[:10] or None,
        "incident_bar": _local(conditions.get(_DYN + "hasIncidentBar")),
        "transmission_bar": _local(conditions.get(_DYN + "hasTransmissionBar")),
        "striker_bar": _local(conditions.get(_DYN + "hasStrikerBar")),
        "pulse_shaper": _local(conditions.get(_DYN + "hasPulseShaper")),
        "incident_gauge": _local(gauges.get("incident") or conditions.get(_DYN + "hasIncidentStrainGauge")),
        "transmission_gauge": _local(gauges.get("transmitted")
                                     or conditions.get(_DYN + "hasTransmissionStrainGauge")),
        "striker_velocity_m_s": extract_numeric_value(conditions.get(_DYN + "hasStrikerVelocity")),
        "striker_length_mm": extract_numeric_value((equipment.get("striker_bar") or {}).get("length")),
        "material": _local(material),
        "n_samples": int(len(state.raw_df)) if state.raw_df is not None else None,
        "weights": alignment_weights(align),
        "k_linear": form_number(align, "hasKLinear"),
        "front_threshold": form_number(align, "hasFrontThreshold"),
        "response_end": response_end(state),
    }
    results = response_results(state, si=True) if state.calculation_results_si else {}
    pulses = {p: _array(results.get(f"{p}_windowed")) for p in ("incident", "transmitted", "reflected")}
    peak_i = _peak(pulses["incident"])
    out["amp_t_over_i"] = _ratio(_peak(pulses["transmitted"]), peak_i)
    out["amp_r_over_i"] = None if state.is_elastic else _ratio(_peak(pulses["reflected"]), peak_i)
    metrics = state.metrics_result
    science = getattr(metrics, "science_window", None) if metrics is not None else None
    window = (int(science.start_idx), int(science.end_idx)) if science is not None else None
    fbc = metrics.metrics.get("FBC_Plateau") if metrics is not None else None
    out["fbc"] = _finite(fbc.value) if fbc is not None and not fbc.skipped else None
    if state.is_elastic:
        out.update(curve_results(None, None, None, None, None))
    else:
        out.update(curve_results(_array(results.get("strain_1w")), _array(results.get("stress_1w")),
                                 _array(results.get("strain_rate_1w")), _array(results.get("stress_3w")),
                                 window))
    out["e_ref_gpa"] = reference_modulus_gpa(material, ontology_manager) if material else None
    out["curves"] = _curves(results, state.is_elastic)
    return out


def curve_results(
    strain: np.ndarray | None, stress: np.ndarray | None, rate: np.ndarray | None,
    stress_3w: np.ndarray | None, window: tuple[int, int] | None,
) -> dict[str, float | None]:
    """
    E, the 0.2 % offset yield, peak stress, max strain, plateau rate, flow stress, 1w-3w RMS.

    Parameters
    ----------
    strain, stress, rate : np.ndarray or None
        The 1-wave engineering strain, stress (Pa) and strain rate (1/s),
        compression positive.
    stress_3w : np.ndarray or None
        The 3-wave stress (Pa), for the 1w-3w RMS.
    window : tuple of (int, int) or None
        The science window (indices); ``None``: where the strain rate
        exceeds :data:`_PLATEAU_RATE_FRAC` of its peak.

    Returns
    -------
    dict
        ``e_gpa``, ``yield_mpa``, ``peak_stress_mpa``, ``max_strain``,
        ``plateau_strain_rate``, ``flow_stress_mpa``, ``rms_1w_3w_pct``;
        ``None`` for what the curve cannot give: E and the yield when the
        strain does not vary (or is not finite) over the fitted branch.
    """
    keys = ("e_gpa", "yield_mpa", "peak_stress_mpa", "max_strain", "plateau_strain_rate",
            "flow_stress_mpa", "rms_1w_3w_pct")
    out: dict[str, float | None] = dict.fromkeys(keys)
    if strain is None or stress is None or len(stress) == 0 or not np.isfinite(stress).any():
        return out
    n = min(len(strain), len(stress))
    strain, stress = strain[:n], stress[:n]
    i_peak = int(np.nanargmax(stress))
    peak = float(stress[i_peak])
    if not peak > 0:
        return out
    out["peak_stress_mpa"] = peak / 1e6
    out["max_strain"] = _finite(np.nanmax(strain))
    load_s, load_e = stress[: i_peak + 1], strain[: i_peak + 1]
    low = _first_at_or_above(load_s, _E_FIT_LOW * peak)
    high = _first_at_or_above(load_s, _E_FIT_HIGH * peak)
    if low is not None and high is not None and high - low >= _E_FIT_MIN_POINTS:
        fit_e, fit_s = load_e[low:high + 1], load_s[low:high + 1]
    else:
        fit_e = fit_s = None
    # a strain that does not move over the branch (the 1-wave strain not started yet, check 11's
    # toe) or a non-finite sample has no slope: no E, rather than a least-squares failure
    if fit_e is not None and np.isfinite(fit_e).all() and np.isfinite(fit_s).all() and np.ptp(fit_e) > 0:
        slope, intercept = np.polyfit(fit_e, fit_s, 1)
        if slope > 0:
            out["e_gpa"] = float(slope) / 1e9
            # offset line: sigma = E * (eps - eps0 - offset), eps0 where the fit crosses zero
            eps0 = -intercept / slope
            below = np.nonzero(load_s[high:] <= slope * (load_e[high:] - eps0 - _YIELD_OFFSET))[0]
            if below.size:
                out["yield_mpa"] = float(load_s[high + below[0]]) / 1e6
    plateau = _plateau(rate, window, n)
    if plateau is not None:
        lo, hi = plateau
        if rate is not None:
            out["plateau_strain_rate"] = _finite(np.nanmedian(rate[lo:hi]))
        out["flow_stress_mpa"] = _finite(np.nanmedian(stress[lo:hi]) / 1e6)
        if stress_3w is not None and len(stress_3w) >= hi:
            diff = stress[lo:hi] - stress_3w[lo:hi]
            out["rms_1w_3w_pct"] = _finite(100.0 * np.sqrt(np.nanmean(diff ** 2)) / peak)
    return out


def _plateau(rate: np.ndarray | None, window: tuple[int, int] | None, n: int) -> tuple[int, int] | None:
    if window is not None:
        lo, hi = max(0, window[0]), min(n, window[1])
        return (lo, hi) if hi > lo else None
    if rate is None or not np.isfinite(rate).any():
        return None
    above = np.nonzero(rate[:n] >= _PLATEAU_RATE_FRAC * np.nanmax(rate[:n]))[0]
    return (int(above[0]), int(above[-1]) + 1) if above.size else None


def _first_at_or_above(values: np.ndarray, level: float) -> int | None:
    hits = np.nonzero(values >= level)[0]
    return int(hits[0]) if hits.size else None


def reference_modulus_gpa(material: str, ontology_manager: OntologyManager) -> float | None:
    """The material's ``dyn:hasElasticModulus`` in GPa, or ``None`` (check 12's and the flag's reference)."""
    try:
        props = ontology_manager.shpb_queries.get_specimen_material_properties(material)
        value = props.get("hasElasticModulus")
        if value is None:
            return None
        return float(ontology_manager.domain_queries.convert_property_to_si(value, "dyn:hasElasticModulus")) / 1e9
    except Exception as exc:  # the reference informs; any lookup failure leaves it blank
        logger.debug("No reference modulus for %s: %s", material, exc)
        return None


def _curves(results: Mapping[str, Any], is_elastic: bool) -> dict[str, list[float]]:
    """The 1-wave and 3-wave stress-strain curves, downsampled: strain in %, stress in MPa (none if elastic)."""
    out: dict[str, list[float]] = {}
    if is_elastic:
        return out
    for wave in ("1w", "3w"):
        strain, stress = _array(results.get(f"strain_{wave}")), _array(results.get(f"stress_{wave}"))
        if strain is None or stress is None:
            continue
        span = _span(stress)
        if span is None:
            continue
        idx = _sample(span)
        out[f"strain_{wave}"] = _round(strain[idx] * 100)
        out[f"stress_{wave}"] = _round(stress[idx] / 1e6)
    return out


def _span(values: np.ndarray) -> tuple[int, int] | None:
    finite = np.where(np.isfinite(values), np.abs(values), 0.0)
    if not finite.size or not finite.max() > 0:
        return None
    above = np.nonzero(finite >= _CURVE_EDGE_FRAC * finite.max())[0]
    return int(above[0]), int(above[-1]) + 1


def _sample(span: tuple[int, int]) -> np.ndarray:
    lo, hi = span
    return np.unique(np.linspace(lo, hi - 1, min(_CURVE_POINTS, hi - lo)).astype(int))


def _round(values: np.ndarray) -> list[float]:
    return [float(f"{v:.5g}") if np.isfinite(v) else None for v in np.asarray(values, dtype=float)]


# ============================================================================
# The row: one test, from the service's result
# ============================================================================

def run_status(result: Any) -> str:
    """``"saved"`` (written), ``"asked"`` (the search asks), ``"dry-run"`` (would save) or ``"failed"``."""
    if getattr(result, "written", False):
        return "saved"
    if (getattr(result, "alignment_search", None) or {}).get("asks"):
        return "asked"
    return "dry-run" if getattr(result, "ok", False) else "failed"


def build_row(result: Any, report_dir: Path | str | None = None) -> dict[str, Any]:
    """
    The row file of one analysis, from a :class:`~dynamat.services.shpb_tests.SHPBSaveResult`.

    Parameters
    ----------
    result : SHPBSaveResult
        Read by attribute (``summary``, ``checks``, ``alignment_search``,
        ``ensemble_spread``, ``member_agreement``, ...); a failed analysis
        gives a row with its identity and errors.
    report_dir : path-like or None, optional
        The report directory, to link the diagnostic PNG relatively.

    Returns
    -------
    dict
        JSON-ready, :data:`ROW_VERSION`; the per-test inputs of
        :func:`table_records` and :func:`dashboard_data` (the session
        columns and the flags are worked out at the rebuild).
    """
    from dynamat.mechanical.shpb.core import decision_rules as D
    from dynamat.mechanical.shpb.core import pulse_alignment as PA

    summary = dict(getattr(result, "summary", None) or {})
    checks = getattr(result, "checks", None)
    by_number = {c.number: c for c in checks.results} if checks is not None else {}
    search = getattr(result, "alignment_search", None) or {}
    shift_source = getattr(result, "shift_source", None)
    status = run_status(result)
    if getattr(result, "ensemble_spread", None) is not None:
        ensemble_note = None
    elif shift_source == "User" and getattr(result, "computed_shifts", None) is None:
        ensemble_note = "n/a (User)"
    elif search.get("asks"):
        ensemble_note = "n/a (asked)"
    elif getattr(result, "shifts", None) is not None:
        ensemble_note = "n/a (replay)"
    else:
        ensemble_note = "n/a"
    toe = by_number.get(11)
    timing = by_number.get(8)
    diagnostics = getattr(result, "diagnostics", None) or {}
    png = diagnostics.get("png")
    return {
        "row_version": ROW_VERSION,
        "test_id": getattr(result, "test_id", None),
        "specimen_id": getattr(result, "specimen_id", None),
        "is_elastic": bool(getattr(result, "is_elastic", False)),
        "status": status,
        "mode": getattr(result, "mode", None),
        "dry_run": bool(getattr(result, "dry_run", True)),
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_s": getattr(result, "elapsed_s", None),
        "code_sha": code_sha(),
        "rules_version": D.RULES_VERSION,
        "ensemble": {"pass1_runs": PA.ENSEMBLE_PASS1_RUNS, "pass2_runs": PA.ENSEMBLE_PASS2_RUNS,
                     "popsize": PA.DE_POPSIZE, "agreement_samples": PA.MEMBER_AGREEMENT_SAMPLES},
        "errors": list(getattr(result, "errors", ()) or ()),
        "summary": summary,
        "windows": {p: list(w) for p, w in (getattr(result, "windows", None) or {}).items()},
        "window_source": getattr(result, "window_source", None),
        "window_sources": dict(getattr(result, "window_sources", None) or {}),
        "computed_windows": {p: list(w) for p, w in (getattr(result, "computed_windows", None) or {}).items()},
        "detection_source": dict(getattr(result, "detection_source", None) or {}),
        "shifts": _list(getattr(result, "shifts", None)),
        "search_bounds": [list(b) for b in getattr(result, "search_bounds", None) or ()],
        "stored_shifts": _list(getattr(result, "stored_shifts", None)),
        "shift_source": shift_source,
        "computed_shifts": _list(getattr(result, "computed_shifts", None)),
        "search_region": getattr(result, "search_region", None),
        "seed": getattr(result, "seed", None),
        "ensemble_spread": _list(getattr(result, "ensemble_spread", None)),
        "member_agreement": _list(getattr(result, "member_agreement", None)),
        "ensemble_note": ensemble_note,
        "checks": [{"number": c.number, "status": c.status, "title": c.title, "detail": c.detail,
                    "value": c.value, "unit": c.unit, "limits": c.limits}
                   for c in (checks.results if checks is not None else [])],
        "toe_strain": toe.value if toe is not None and toe.status != "n/a" else None,
        "timing_rms": timing.value if timing is not None and timing.status != "n/a" else None,
        "diagnostic_png": _relative(png, report_dir),
    }


def write_row(row: Mapping[str, Any], report_dir: Path | str) -> Path:
    """
    Write a row file into *report_dir*, atomically.

    Parameters
    ----------
    row : mapping
        From :func:`build_row`.
    report_dir : path-like
        Created if missing.

    Returns
    -------
    pathlib.Path
        ``<report_dir>/<test>_row.json``.
    """
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{_stem(row.get('test_id'))}{ROW_SUFFIX}"
    _atomic_write(path, json.dumps(row, indent=1, default=_json_default))
    return path


def update_dashboard(result: Any, report_dir: Path | str) -> dict[str, Path]:
    """
    Write *result*'s row into *report_dir* and rebuild the directory's CSV, data and page.

    Parameters
    ----------
    result : SHPBSaveResult
        One analysis (any status).
    report_dir : path-like
        The report directory.

    Returns
    -------
    dict of str to pathlib.Path
        ``row``, ``csv``, ``data``, ``index``.
    """
    row_path = write_row(build_row(result, report_dir), report_dir)
    return {"row": row_path, **rebuild_dashboard(report_dir)}


# ============================================================================
# The rebuild: every row of a directory -> runs.csv, run_data.json, index.html
# ============================================================================

def read_rows(report_dir: Path | str) -> list[dict[str, Any]]:
    """Every readable row file of *report_dir* (of a version in :data:`_READ_ROW_VERSIONS`), by test ID."""
    rows = []
    for path in sorted(Path(report_dir).glob(f"*{ROW_SUFFIX}")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # a row being written by a parallel run, or damaged
            logger.debug("Dashboard skips %s: %s", path, exc)
            continue
        if isinstance(row, dict) and row.get("row_version") in _READ_ROW_VERSIONS and row.get("test_id"):
            rows.append(row)
    return sorted(rows, key=lambda r: str(r["test_id"]))


def write_report_info(report_dir: Path | str, *, title: str | None = None,
                      subtitle: str | None = None) -> ReportInfo:
    """
    The directory's ``report.json``, with *title* / *subtitle* laid over it and saved.

    The creation time is set on the first call and kept.  A ``None``
    argument keeps the stored value; an empty string clears it.

    Parameters
    ----------
    report_dir : path-like
        The report directory (created if missing).
    title, subtitle : str or None, optional
        The page's heading and the line under it.

    Returns
    -------
    ReportInfo
        ``title`` / ``subtitle`` (``None`` when never given) and ``created``.
    """
    out = Path(report_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / INFO_FILE
    stored: dict[str, Any] = {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
        stored = loaded if isinstance(loaded, dict) else {}
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as exc:  # damaged: start again, the next write repairs it
        logger.warning("%s unreadable (%s); its title and creation time are reset", path, exc)
    info: ReportInfo = {
        "title": stored.get("title") if title is None else (title or None),
        "subtitle": stored.get("subtitle") if subtitle is None else (subtitle or None),
        "created": stored.get("created") or datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    if info != stored:
        _atomic_write(path, json.dumps(info, indent=1))
    return info


def rebuild_dashboard(report_dir: Path | str, title: str | None = None,
                      subtitle: str | None = None) -> dict[str, Path]:
    """
    Rebuild ``runs.csv``, ``run_data.json`` and ``index.html`` from the row files.

    Parameters
    ----------
    report_dir : path-like
        The report directory.
    title, subtitle : str or None, optional
        Saved to ``report.json`` (:func:`write_report_info`) and kept by
        later rebuilds; ``None`` keeps the stored ones.  With no title
        ever given, the page's title is the directory's name.

    Returns
    -------
    dict of str to pathlib.Path
        ``csv``, ``data`` and ``index``.
    """
    out = Path(report_dir)
    info = write_report_info(out, title=title, subtitle=subtitle)
    rows = read_rows(out)
    data = dashboard_data(rows, title=info.get("title") or out.resolve().name,
                          subtitle=info.get("subtitle"), created=info.get("created"))
    _atomic_write(out / CSV_FILE, records_to_csv(table_records(rows)))
    _atomic_write(out / DATA_FILE, json.dumps(data, indent=1, allow_nan=False))
    _atomic_write(out / INDEX_FILE, render_page(data))
    return {"csv": out / CSV_FILE, "data": out / DATA_FILE, "index": out / INDEX_FILE}


def session_key(row: Mapping[str, Any]) -> str:
    """``date | incident bar | transmission bar | striker bar`` of a row (blank parts kept)."""
    s = row.get("summary") or {}
    return " | ".join(str(s.get(k) or "?") for k in ("test_date", "incident_bar", "transmission_bar",
                                                       "striker_bar"))


def _sessions(rows: Sequence[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    out: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        out[session_key(row)].append(row)
    return dict(sorted(out.items()))


def session_spread(values: Iterable[float | None], floor: float) -> tuple[float, float] | None:
    """
    ``(median, scaled MAD)`` of a session's values, the MAD floored at *floor*.

    Parameters
    ----------
    values : iterable of float or None
        One per test; ``None`` and non-finite values are left out.
    floor : float
        Lower limit of the MAD (same unit as the values).

    Returns
    -------
    tuple of (float, float) or None
        ``None`` with fewer than :data:`SESSION_MIN_TESTS` values.
    """
    finite = np.array([float(v) for v in values if v is not None and np.isfinite(v)], dtype=float)
    if finite.size < SESSION_MIN_TESTS:
        return None
    median = float(np.median(finite))
    mad = _MAD_SCALE * float(np.median(np.abs(finite - median)))
    return median, max(mad, floor)


def mad_deviation(value: float | None, spread: tuple[float, float] | None) -> tuple[float, float] | None:
    """``(value - median, (value - median) / MAD)`` against a :func:`session_spread`, or ``None``.

    A zero MAD (a floor of 0 on identical values) gives 0 MAD for no gap, infinite otherwise.
    """
    if value is None or spread is None or not np.isfinite(value):
        return None
    median, mad = spread
    gap = float(value) - median
    if mad <= 0:
        return gap, 0.0 if gap == 0 else math.copysign(math.inf, gap)
    return gap, gap / mad


def table_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """
    One flat record per row (the CSV columns, :data:`CSV_COLUMNS`), with the session columns and flags.

    Sorted by session, then test ID (the shot order).  ``flags`` maps a
    column key to the reason its cell is flagged (``"status"`` for a
    failed or asked run, ``"checks"`` for any failed check); the CSV
    joins them as ``key: reason | ...``.

    Parameters
    ----------
    rows : sequence of mapping
        Row files' contents (:func:`read_rows`).

    Returns
    -------
    list of dict
    """
    records = []
    for key, members in _sessions(rows).items():
        spreads = _session_spreads(members)
        for row in sorted(members, key=lambda r: str(r["test_id"])):
            record = _record(row, key)
            _apply_session(record, row, spreads)
            record["flags"] = _flags(record, row, spreads)
            records.append(record)
    return records


def _session_spreads(members: Sequence[Mapping[str, Any]]) -> dict[str, tuple[float, float] | None]:
    shifts = [r.get("shifts") or [None, None] for r in members]
    spec = [r for r in members if not r.get("is_elastic")]
    return {
        "shift_t": session_spread((s[0] for s in shifts), _SHIFT_MAD_FLOOR),
        "shift_r": session_spread((s[1] for r, s in zip(members, shifts) if not r.get("is_elastic")),
                                  _SHIFT_MAD_FLOOR),
        "striker_velocity_m_s": session_spread(
            ((r.get("summary") or {}).get("striker_velocity_m_s") for r in members), 0.0),
        "fbc": session_spread(((r.get("summary") or {}).get("fbc") for r in spec), _FBC_MAD_FLOOR),
        "timing_rms": session_spread((r.get("timing_rms") for r in spec), _TIMING_MAD_FLOOR),
        "rms_1w_3w_pct": session_spread(((r.get("summary") or {}).get("rms_1w_3w_pct") for r in spec),
                                        _RMS13_MAD_FLOOR),
    }


def _record(row: Mapping[str, Any], key: str) -> dict[str, Any]:
    s = row.get("summary") or {}
    windows = row.get("windows") or {}
    shifts = row.get("shifts") or [None, None]
    # The search's own pair is what its box bounds; an operator shift beside it is judged by its source
    searched = row.get("computed_shifts") or shifts
    bounds = row.get("search_bounds") or []
    stored = row.get("stored_shifts") or [None, None]
    elastic = bool(row.get("is_elastic"))
    spread = row.get("ensemble_spread")
    agreement = row.get("member_agreement")
    note = row.get("ensemble_note")
    e, e_ref = s.get("e_gpa"), s.get("e_ref_gpa")
    record: dict[str, Any] = {
        "test_id": row.get("test_id"), "specimen_id": row.get("specimen_id") or "",
        "material": s.get("material") or "", "session": key,
        "striker_length_mm": s.get("striker_length_mm"), "striker_velocity_m_s": s.get("striker_velocity_m_s"),
        "pulse_shaper": s.get("pulse_shaper") or "",
        "status": row.get("status"), "elapsed_s": row.get("elapsed_s"),
        "start_incident": (windows.get("incident") or [None])[0],
        "start_transmitted": (windows.get("transmitted") or [None])[0],
        "start_reflected": "n/a" if elastic else (windows.get("reflected") or [None])[0],
        "detection_source": _detection_summary(row.get("detection_source") or {}, row.get("window_source")),
        "amp_t_over_i": s.get("amp_t_over_i"), "amp_r_over_i": "n/a" if elastic else s.get("amp_r_over_i"),
        "shift_t": shifts[0], "shift_r": "n/a" if elastic else shifts[1],
        "bounds_t": _box(bounds[0]) if len(bounds) > 0 else "",
        "bounds_r": "n/a" if elastic else (_box(bounds[1]) if len(bounds) > 1 else ""),
        "bound_dist_t_pct": _bound_distance(searched[0], bounds[0] if bounds else None),
        "bound_dist_r_pct": "n/a" if elastic else _bound_distance(searched[1], bounds[1] if len(bounds) > 1 else None),
        "ensemble_std_t": note if note else spread[0],
        "ensemble_std_r": "n/a" if elastic else (note if note else spread[1]),
        "member_agreement": note if note else (f"{agreement[0]}/{agreement[1]}" if agreement else ""),
        "seed": row.get("seed"), "front_threshold": s.get("front_threshold"),
        "response_end": s.get("response_end"),
        "shift_source": row.get("shift_source") or "",
        "fbc": s.get("fbc"), "timing_rms": row.get("timing_rms"), "rms_1w_3w_pct": s.get("rms_1w_3w_pct"),
        "e_gpa": e, "e_over_ref": e / e_ref if e is not None and e_ref else None,
        "yield_mpa": s.get("yield_mpa"), "peak_stress_mpa": s.get("peak_stress_mpa"),
        "max_strain_pct": _pct(s.get("max_strain")), "plateau_strain_rate": s.get("plateau_strain_rate"),
        "toe_strain_pct": _pct(row.get("toe_strain")),
        "checks": "".join(_CHECK_CHARS.get(c["status"], "?") for c in row.get("checks") or []),
        "run_at": row.get("run_at"), "mode": row.get("mode"), "code_sha": row.get("code_sha") or "",
        "rules_version": row.get("rules_version"), "test_date": s.get("test_date") or "",
        "incident_bar": s.get("incident_bar") or "", "transmission_bar": s.get("transmission_bar") or "",
        "striker_bar": s.get("striker_bar") or "", "incident_gauge": s.get("incident_gauge") or "",
        "transmission_gauge": s.get("transmission_gauge") or "", "window_source": row.get("window_source") or "",
        "search_region": row.get("search_region") or "", "stored_shift_t": stored[0],
        "stored_shift_r": None if elastic else stored[1],
        "computed_shift_t": (row.get("computed_shifts") or [None])[0],
        "computed_shift_r": "n/a" if elastic else (row.get("computed_shifts") or [None, None])[1],
        "e_ref_gpa": e_ref,
        "flow_stress_mpa": s.get("flow_stress_mpa"), "diagnostic_png": row.get("diagnostic_png") or "",
        "errors": " | ".join(row.get("errors") or []),
    }
    for k in ("session_dev_t", "session_dev_t_mad", "session_dev_r", "session_dev_r_mad"):
        record[k] = None
    return record


def _apply_session(record: dict[str, Any], row: Mapping[str, Any],
                   spreads: Mapping[str, tuple[float, float] | None]) -> None:
    shifts = row.get("shifts") or [None, None]
    for axis, value in (("t", shifts[0]), ("r", shifts[1])):
        if axis == "r" and row.get("is_elastic"):
            record["session_dev_r"] = record["session_dev_r_mad"] = "n/a"
            continue
        dev = mad_deviation(value, spreads[f"shift_{axis}"])
        if dev is not None:
            record[f"session_dev_{axis}"], record[f"session_dev_{axis}_mad"] = dev


def _flags(record: Mapping[str, Any], row: Mapping[str, Any],
           spreads: Mapping[str, tuple[float, float] | None]) -> dict[str, str]:
    """Column key -> reason, for every rule that fires on this test."""
    flags: dict[str, str] = {}
    s = row.get("summary") or {}
    status = row.get("status")
    if status in ("failed", "asked"):
        errors = row.get("errors") or []
        flags["status"] = f"{status}: {errors[0]}" if errors else status
    # Identity: the striker against the session's
    velocity, spread = s.get("striker_velocity_m_s"), spreads["striker_velocity_m_s"]
    if velocity is not None and spread is not None and spread[0] and (
            abs(velocity - spread[0]) > STRIKER_VELOCITY_TOLERANCE * abs(spread[0])):
        flags["striker_velocity_m_s"] = (f"striker velocity {velocity:.2f} m/s, session median "
                                         f"{spread[0]:.2f} (> {STRIKER_VELOCITY_TOLERANCE:.0%} off)")
    # Detection: default parameters, a window cut
    defaults = [p for p, src in (row.get("detection_source") or {}).items() if src == "default"]
    if defaults and row.get("window_source") != "User":
        flags["detection_source"] = f"default detection parameters ({', '.join(defaults)})"
    cut = _window_cuts(row, s.get("n_samples"))
    for pulse, reason in cut.items():
        flags[f"start_{pulse}"] = reason
    # Alignment: on a bound, loose or split ensemble
    for axis in ("t", "r"):
        dist = record.get(f"bound_dist_{axis}_pct")
        if isinstance(dist, (int, float)) and dist < 100 * BOUND_NEAR_FRACTION:
            flags[f"bound_dist_{axis}_pct"] = (f"{axis.upper()} shift {dist:.0f} % of the half-width from a "
                                              f"bound (< {BOUND_NEAR_FRACTION:.0%})")
        std = record.get(f"ensemble_std_{axis}")
        if isinstance(std, (int, float)) and std > ENSEMBLE_STD_MAX:
            flags[f"ensemble_std_{axis}"] = f"pass-2 std {axis.upper()} {std:.0f} samples (> {ENSEMBLE_STD_MAX:.0f})"
    agreement = row.get("member_agreement")
    if agreement and agreement[0] < MIN_AGREEING_MEMBERS:
        flags["member_agreement"] = (f"{agreement[0]} of {agreement[1]} pass-2 members within "
                                     f"{(row.get('ensemble') or {}).get('agreement_samples')} samples "
                                     f"(< {MIN_AGREEING_MEMBERS})")
    # Session consistency
    for axis in ("t", "r"):
        mads = record.get(f"session_dev_{axis}_mad")
        if isinstance(mads, (int, float)) and abs(mads) > SESSION_MAD_LIMIT:
            flags[f"session_dev_{axis}_mad"] = (f"{axis.upper()} {record[f'session_dev_{axis}']:+.0f} samples "
                                               f"off the session median ({mads:+.1f} MAD)")
    # Equilibrium: outside the session spread
    for key, label in (("fbc", "FBC"), ("timing_rms", "timing RMS"), ("rms_1w_3w_pct", "1w-3w RMS")):
        dev = mad_deviation(record.get(key) if isinstance(record.get(key), (int, float)) else None, spreads[key])
        if dev is not None and abs(dev[1]) > SESSION_MAD_LIMIT:
            flags[key] = f"{label} {dev[1]:+.1f} MAD off the session median {spreads[key][0]:.3g}"
    # Results: the toe, E against the reference
    toe = row.get("toe_strain")
    if toe is not None and toe > TOE_STRAIN_FLAG:
        flags["toe_strain_pct"] = f"toe strain {100 * toe:.2f} % (> {100 * TOE_STRAIN_FLAG:.1f} %)"
    ratio = record.get("e_over_ref")
    if isinstance(ratio, (int, float)) and abs(ratio - 1.0) > E_REFERENCE_TOLERANCE:
        flags["e_over_ref"] = (f"E {record['e_gpa']:.0f} GPa is {ratio:.2f} x the reference "
                               f"{record['e_ref_gpa']:.0f} GPa (outside +/-{E_REFERENCE_TOLERANCE:.0%})")
    # Checks: any failure
    failed = [c for c in row.get("checks") or [] if c["status"] == "fail"]
    if failed:
        flags["checks"] = "failed: " + "; ".join(f"{c['number']} {c['title']}" for c in failed)
    return flags


def _window_cuts(row: Mapping[str, Any], n_samples: int | None) -> dict[str, str]:
    """Pulse -> reason, for a window on the record's edge or a segment cutting the lobe (check 5)."""
    out = {}
    for pulse, (start, end) in (row.get("windows") or {}).items():
        if start <= 0 or (n_samples and end >= n_samples):
            out[pulse] = f"{pulse} window ({start}, {end}) at the record edge (0..{n_samples})"
    lobe = next((c for c in row.get("checks") or [] if c["number"] == 5 and c["status"] == "fail"), None)
    if lobe is not None:
        for pulse in (row.get("windows") or {}):
            if f"{pulse}:" in (lobe.get("detail") or "") and pulse not in out:
                out[pulse] = f"segment cuts the pulse: {lobe['detail']}"
    return out


def records_to_csv(records: Sequence[Mapping[str, Any]]) -> str:
    """The CSV text of :func:`table_records` (:data:`CSV_COLUMNS`; flags as ``key: reason | ...``)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for record in records:
        cells = []
        for key in CSV_COLUMNS:
            value = record.get(key)
            if key == "flags":
                value = " | ".join(f"{k}: {v}" for k, v in (value or {}).items())
            cells.append("" if value is None else value)
        writer.writerow(cells)
    return buffer.getvalue()


# ============================================================================
# The page data and the page
# ============================================================================

def dashboard_data(rows: Sequence[Mapping[str, Any]], *, title: str, subtitle: str | None = None,
                   created: str | None = None) -> RunDashboard:
    """
    The page's data (``run_data.json``) from the row files.

    Parameters
    ----------
    rows : sequence of mapping
        Row files' contents (:func:`read_rows`).
    title : str
        The page's heading (``run.title``).
    subtitle : str or None, optional
        The line under it.
    created : str or None, optional
        The report directory's creation time (ISO 8601); ``None``: the
        latest row's ``run_at``.

    Returns
    -------
    RunDashboard
        JSON-ready (non-finite numbers as ``None``); sessions in date
        order (``S1`` ...), tests by session then shot order.
    """
    records = table_records(rows)
    by_id = {r["test_id"]: r for r in rows}
    sessions: dict[str, RunSession] = {}
    tests: list[RunTest] = []
    matched: list[KnownIssue] = []
    for record in records:
        row = by_id[record["test_id"]]
        s = row.get("summary") or {}
        key = record["session"]
        if key not in sessions:
            sessions[key] = {
                "id": f"S{len(sessions) + 1}", "key": key, "date": s.get("test_date"),
                "incident_bar": s.get("incident_bar"), "transmission_bar": s.get("transmission_bar"),
                "striker_bar": s.get("striker_bar"), "striker_length_mm": s.get("striker_length_mm"),
                "tests": [], "shapers": [], "materials": [], "velocity_range": None, "judged": False,
            }
        session = sessions[key]
        session["tests"].append(record["test_id"])
        gauges: Gauges = {"incident": s.get("incident_gauge"), "transmission": s.get("transmission_gauge")}
        flags, issues = _page_flags(record, row, gauges)
        matched.extend(i for i in issues if i not in matched)
        tests.append(_test_entry(record, row, session["id"], gauges, flags))
    for session in sessions.values():
        members = [t for t in tests if t["session"] == session["id"]]
        session["shapers"] = sorted({t["pulse_shaper"] for t in members if t["pulse_shaper"]})
        session["materials"] = sorted({t["material"] for t in members if t["material"]})
        speeds = sorted(t["striker_velocity_m_s"] for t in members if t["striker_velocity_m_s"] is not None)
        session["velocity_range"] = [speeds[0], speeds[-1]] if speeds else None
        session["judged"] = len(members) >= SESSION_MIN_TESTS
    data: RunDashboard = {"schema": SCHEMA, "run": _run_info(rows, records, title, subtitle, created, matched),
                          "sessions": list(sessions.values()), "tests": tests}
    return _json_safe(data)


def _page_flags(record: Mapping[str, Any], row: Mapping[str, Any],
                gauges: Gauges) -> tuple[list[Flag], list[KnownIssue]]:
    """The record's flags with their tiers, a failed check one flag each; the known issues matched."""
    flags: list[Flag] = []
    matched: list[KnownIssue] = []
    for key, text in record["flags"].items():
        if key != "checks":
            flags.append({"key": key, "tier": FLAG_TIERS.get(key, "review"), "label": FLAG_LABELS.get(key, key),
                          "text": text})
            continue
        for check in row.get("checks") or []:
            if check["status"] != "fail":
                continue
            issue = next((i for i in KNOWN_ISSUES if i.explains(check["number"], gauges)), None)
            if issue is not None and issue not in matched:
                matched.append(issue)
            flags.append({"key": f"check_{check['number']}", "tier": "known" if issue else CHECK_FLAG_TIER,
                          "label": f"Check {check['number']}",
                          "text": f"{check['title']}: {check.get('detail') or 'fail'}"})
    return flags, matched


def _test_entry(record: Mapping[str, Any], row: Mapping[str, Any], session: str, gauges: Gauges,
                flags: list[Flag]) -> RunTest:
    s = row.get("summary") or {}
    curves = s.get("curves") or {}
    return {
        "id": record["test_id"], "specimen": record["specimen_id"], "material": record["material"],
        "session": session, "status": record["status"], "mode": row.get("mode"),
        "elastic": bool(row.get("is_elastic")), "elapsed_s": record["elapsed_s"],
        "striker_velocity_m_s": record["striker_velocity_m_s"], "pulse_shaper": record["pulse_shaper"],
        "gauges": gauges,
        "detection": {"windows": row.get("windows"), "source": row.get("detection_source"),
                      "window_source": row.get("window_source"), "front_threshold": record["front_threshold"],
                      "response_end": record["response_end"],
                      "amp_t_over_i": record["amp_t_over_i"], "amp_r_over_i": record["amp_r_over_i"]},
        "alignment": {"shifts": row.get("shifts"), "computed_shifts": row.get("computed_shifts"),
                      "bounds": row.get("search_bounds") or [],
                      "stored_shifts": row.get("stored_shifts"), "source": record["shift_source"],
                      "search_region": row.get("search_region"), "seed": record["seed"],
                      "ensemble_note": row.get("ensemble_note"), "ensemble_std": row.get("ensemble_spread"),
                      "agreement": row.get("member_agreement"),
                      "session_dev": [record["session_dev_t"], record["session_dev_r"]],
                      "session_dev_mad": [record["session_dev_t_mad"], record["session_dev_r_mad"]]},
        "equilibrium": {"fbc": record["fbc"], "timing_rms": record["timing_rms"],
                        "rms_1w_3w_pct": record["rms_1w_3w_pct"]},
        "results": {"e_gpa": record["e_gpa"], "e_ref_gpa": record["e_ref_gpa"], "yield_mpa": record["yield_mpa"],
                    "peak_stress_mpa": record["peak_stress_mpa"], "flow_stress_mpa": record["flow_stress_mpa"],
                    "max_strain_pct": record["max_strain_pct"],
                    "plateau_strain_rate": record["plateau_strain_rate"],
                    "toe_strain_pct": record["toe_strain_pct"]},
        "checks": [{k: c.get(k) for k in ("number", "title", "status", "value", "unit", "limits", "detail")}
                   for c in row.get("checks") or []],
        "flags": flags,
        "curves": {k: _thin(curves.get(k)) for k in ("strain_1w", "stress_1w", "strain_3w", "stress_3w")},
        "diagnostic": row.get("diagnostic_png") or None,
        "errors": list(row.get("errors") or []),
    }


def _run_info(rows: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]], title: str,
              subtitle: str | None, created: str | None, matched: Sequence[KnownIssue]) -> RunInfo:
    counts = Counter(r["status"] for r in records)
    status = {k: counts[k] for k in _STATUS_ORDER if counts[k]}
    status.update({k: v for k, v in counts.items() if k not in status})
    first = next((r for r in rows if (r.get("summary") or {}).get("weights")), rows[0] if rows else {})
    s0 = first.get("summary") or {}
    return {
        "title": title, "subtitle": subtitle, "kind": RUN_KIND,
        "created": created or max((r.get("run_at") or "" for r in rows), default="") or None,
        "dates": sorted({str(r["run_at"])[:10] for r in rows if r.get("run_at")}),
        "code_sha": sorted({r.get("code_sha") or "unknown" for r in rows}),
        "rules_version": sorted({str(r.get("rules_version")) for r in rows}),
        "status": status,
        "elapsed_s": sum(float(r.get("elapsed_s") or 0.0) for r in rows),
        "method": {"weights": s0.get("weights"), "ensemble": first.get("ensemble"), "k_linear": s0.get("k_linear")},
        "thresholds": {"bound_near_fraction": BOUND_NEAR_FRACTION, "ensemble_std_max": ENSEMBLE_STD_MAX,
                       "min_agreeing_members": MIN_AGREEING_MEMBERS, "session_mad_limit": SESSION_MAD_LIMIT,
                       "session_min_tests": SESSION_MIN_TESTS,
                       "striker_velocity_tolerance": STRIKER_VELOCITY_TOLERANCE,
                       "e_reference_tolerance": E_REFERENCE_TOLERANCE, "toe_strain_flag": TOE_STRAIN_FLAG},
        "known_issues": [i.text for i in matched],
    }


def page_template() -> str:
    """The page template (package data ``dynamat/mechanical/shpb/templates/run_dashboard.html``)."""
    resource = resources.files("dynamat.mechanical.shpb") / _TEMPLATE_DIR / _TEMPLATE_FILE
    return resource.read_text(encoding="utf-8")


def render_page(data: Mapping[str, Any]) -> str:
    """
    The dashboard page: :func:`page_template` with *data* injected as JSON.

    Parameters
    ----------
    data : mapping
        From :func:`dashboard_data`.

    Returns
    -------
    str
        The HTML document.  ``</`` in the JSON is written ``<\\/``, so no
        string in the data can close the ``<script>`` element.

    Raises
    ------
    ValueError
        The template lacks the data placeholder (a broken package).
    """
    template = page_template()
    if _DATA_PLACEHOLDER not in template:
        raise ValueError(f"{_TEMPLATE_FILE} has no {_DATA_PLACEHOLDER} placeholder")
    text = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    return template.replace(_DATA_PLACEHOLDER, text, 1)


def _thin(values: Sequence[float | None] | None) -> list[float | None]:
    return [None if v is None else round(float(v), _PAGE_CURVE_DECIMALS)
            for v in list(values or [])[::_PAGE_CURVE_STEP]]


def _json_safe(value: Any) -> Any:
    """*value* with every non-finite float as ``None`` (``JSON.parse`` has no NaN or Infinity)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


# ============================================================================
# Small helpers
# ============================================================================

def code_sha(start: Path | str | None = None) -> str | None:
    """
    The checked-out commit of the code tree (12 hex digits), read from the git files.

    No ``git`` process runs (a worktree on a drive that records no
    ownership makes ``git`` refuse the repository): ``.git`` (a folder,
    or a worktree's ``gitdir:`` file), ``HEAD``, the ref under the common
    directory or ``packed-refs``.

    Parameters
    ----------
    start : path-like or None, optional
        Where to look upwards from; default this module.

    Returns
    -------
    str or None
        ``None`` outside a git checkout (an installed wheel) or when the
        files cannot be read.
    """
    here = Path(start or __file__).resolve()
    try:
        for folder in (here, *here.parents):
            dot = folder / ".git"
            if dot.is_dir():
                gitdir = dot
            elif dot.is_file():
                text = dot.read_text(encoding="utf-8").strip()
                if not text.startswith("gitdir:"):
                    return None
                gitdir = (folder / text[len("gitdir:"):].strip()).resolve()
            else:
                continue
            head = (gitdir / "HEAD").read_text(encoding="utf-8").strip()
            if not head.startswith("ref:"):
                return head[:12]
            ref = head[len("ref:"):].strip()
            common = gitdir
            if (gitdir / "commondir").is_file():
                common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
            for base in (gitdir, common):
                if (base / ref).is_file():
                    return (base / ref).read_text(encoding="utf-8").strip()[:12]
            packed = common / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    sha, _, name = line.partition(" ")
                    if name.strip() == ref:
                        return sha[:12]
            return None
    except OSError as exc:
        logger.debug("No code SHA: %s", exc)
    return None


def _atomic_write(path: Path, text: str) -> None:
    """Write *text* to a temporary sibling, then replace *path* (a reader never sees half a file)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    try:
        replace_when_free(tmp, path)
    except PermissionError as exc:  # Windows: still held open after the wait; the next rebuild writes it
        logger.warning("%s not replaced (%s); the next rebuild writes it", path, exc)
        tmp.unlink(missing_ok=True)


def _local(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    # a full URI or a CURIE (dyn:StrainGauge_SHPB_002): the local name
    return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1].rsplit(":", 1)[-1]


def _array(value: Any) -> np.ndarray | None:
    if value is None or not hasattr(value, "__len__") or isinstance(value, str):
        return None
    arr = np.asarray(value, dtype=float)
    return arr if arr.ndim == 1 and arr.size else None


def _peak(values: np.ndarray | None) -> float | None:
    if values is None or not np.isfinite(values).any():
        return None
    return float(np.nanmax(np.abs(values)))


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _list(value: Any) -> list | None:
    return None if value is None else list(value)


def _pct(value: Any) -> float | None:
    number = _finite(value)
    return None if number is None else 100.0 * number


def _box(bounds: Sequence[int] | None) -> str:
    return f"[{bounds[0]}, {bounds[1]}]" if bounds else ""


def _bound_distance(shift: int | None, bounds: Sequence[int] | None) -> float | str | None:
    """Distance of *shift* to its nearest bound in % of the half-width; ``"pinned"`` for one candidate."""
    if shift is None or not bounds:
        return None
    lo, hi = bounds
    if hi == lo:
        return "pinned"
    return 100.0 * min(shift - lo, hi - shift) / ((hi - lo) / 2.0)


def _detection_summary(sources: Mapping[str, str], window_source: str | None) -> str:
    if window_source == "User":
        return "user"
    values = list(dict.fromkeys(sources.values()))
    if len(values) == 1:
        return values[0]
    return ", ".join(f"{p[0].upper()}: {s}" for p, s in sources.items())


def _stem(test_id: Any) -> str:
    return str(test_id or "unknown").replace("-", "_")


def _relative(path: Any, base: Path | str | None) -> str | None:
    if path is None:
        return None
    path = Path(path)
    if base is None:
        return path.name
    try:
        return Path(os.path.relpath(path, Path(base))).as_posix()
    except ValueError:  # another drive (Windows): link by absolute URI
        return path.resolve().as_uri()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)
