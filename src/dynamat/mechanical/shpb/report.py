"""
The headless SHPB run dashboard: one row file per analysed test, one page per report directory.

Role
----
Every ``dynamat shpb analyze --report-dir DIR`` (dry run or ``--apply``)
leaves, beside the acceptance checks' JSON and 6-panel PNG
(:func:`~dynamat.mechanical.shpb.checks.write_diagnostics`), a **row
file** ``DIR/<test>_row.json`` (:func:`build_row`, :func:`write_row`) and
a thumbnail ``DIR/<test>_thumb.png``, then rebuilds the page from every
row file in the directory (:func:`rebuild_dashboard`):

- ``DIR/runs.csv`` -- one record per test (:func:`table_records`): the
  identity, run status, detection, alignment, session consistency,
  equilibrium, results and checks columns, and the flags that fired.
  The CSV is the data source; the page renders the same records.
- ``DIR/session_<hash>.png`` -- one panel per session: the 1-wave
  stress-strain curves overlaid (flagged tests in red), the T and R
  shifts against shot order with the session median +/- 3 MAD band, and
  E and the flow stress against the plateau strain rate.
- ``DIR/index.html`` -- the dashboard (:func:`render_html`): a header
  (run dates, code SHA, rules version, method settings, status counts,
  total time, the CSV link), a *needs attention* strip (every test with a
  flag, with its reasons), the session panels, and the main table (one
  row per test, column groups, flagged cells in red with the reason as
  tooltip, the 11-character checks string with a tooltip per check, a
  thumbnail linking to the 6-panel diagnostic, a per-row verdict and note
  kept in the browser's ``localStorage`` and an *export verdicts CSV*
  button).

One file per test, so parallel runs into the same directory never race
on a shared row; each rebuild reads whatever rows exist and replaces the
CSV and the page atomically.  No reference run is needed: the session
(the tests of this directory that share the test date, the incident and
transmission bars and the striker bar) is the reference for the session
and equilibrium columns.

The page is a self-contained local file: inline CSS and JavaScript, no
network, relative image links.  It works without ``localStorage`` (the
verdicts then last as long as the page is open; the export reads them
from the page).

Thresholds
----------
Each flag rule is a module constant: :data:`BOUND_NEAR_FRACTION`,
:data:`ENSEMBLE_STD_MAX`, :data:`MIN_AGREEING_MEMBERS`,
:data:`SESSION_MAD_LIMIT` (with :data:`SESSION_MIN_TESTS` and the MAD
floors), :data:`STRIKER_VELOCITY_TOLERANCE`, :data:`E_REFERENCE_TOLERANCE`
and the toe strain limit of check 11
(:data:`~dynamat.mechanical.shpb.checks.TOE_STRAIN_FLAG`).

Ontology Terms
--------------
None written.  Read from the analysis state (:func:`analysis_summary`):
``dyn:hasTestDate``, ``dyn:hasIncidentBar`` / ``dyn:hasTransmissionBar``
/ ``dyn:hasStrikerBar``, ``dyn:hasStrikerVelocity``, ``dyn:hasPulseShaper``,
``dyn:hasFrontThreshold``, ``dyn:hasKLinear``; the specimen's
``dyn:hasMaterial`` and that material's ``dyn:hasElasticModulus`` (the
reference of E/ref).  The ensemble spread and member agreement are
reported here only: they are not stored on the record.

Related Modules
---------------
- :mod:`dynamat.services.shpb_tests` -- writes a row on every analysis
  with a report directory (:func:`update_dashboard`)
- :mod:`dynamat.mechanical.shpb.checks` -- the checks string, check 8's
  timing RMS, check 11's toe strain, the 6-panel diagnostic linked
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` -- the ensemble
  settings in the header (``ENSEMBLE_PASS1_RUNS`` / ``_PASS2_RUNS``,
  ``DE_POPSIZE``, ``MEMBER_AGREEMENT_SAMPLES``)
- :mod:`dynamat.mechanical.shpb.pipeline` -- the state read by
  :func:`analysis_summary`

Notes
-----
**Results** are computed here from the 1-wave curve, for review only:
E is the least-squares slope of the loading branch between
:data:`_E_FIT_LOW` and :data:`_E_FIT_HIGH` of the peak stress; the 0.2 %
offset yield is the first stress after that branch below the offset line;
the plateau strain rate and the flow stress are medians over the trust
card's science window (else where the strain rate exceeds half its
peak); the 1w-3w RMS is the RMS of the two stress curves' difference
over the same window, in % of the 1-wave peak.  SHPB moduli are
typically far below the material's static modulus, so E/ref mostly
flags; it is the column the user asked for, judged at
:data:`E_REFERENCE_TOLERANCE`.

**Verdict export** writes ``t, verdict, N_dT, N_dR, N_rms1w, N_rms3w,
op_bound_T, op_bound_R, N_toe, A_toe, N_E, A_E, op_thr, note``: the header
of the 2026-10-15 validation verdicts, plus the note.  ``N_dT`` /
``N_dR`` are the shift minus the stored record's shift (blank for a
create), ``op_bound_*`` whether the shift sits within
:data:`BOUND_NEAR_FRACTION` of its box (``on bound`` / ``inside`` /
``pinned``), ``N_toe`` the toe strain, ``N_E`` check 8's timing RMS,
``op_thr`` the t = 0 threshold; the operator-comparison columns
(``N_rms*``, ``A_*``) stay blank: a dashboard run has no operator
curve.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import logging
import math
import os
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .checks import TOE_STRAIN_FLAG

if TYPE_CHECKING:
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

_DYN = "https://dynamat.utep.edu/ontology#"

ROW_SUFFIX = "_row.json"
THUMB_SUFFIX = "_thumb.png"
INDEX_FILE = "index.html"
CSV_FILE = "runs.csv"
#: Schema of a row file; a row of another version is skipped by the rebuild.
ROW_VERSION = 1

# --- Curves stored in a row (thumbnail, session overlays): points per curve ---
_CURVE_POINTS = 300
# A curve is kept from the first to the last sample above this fraction of its peak.
_CURVE_EDGE_FRAC = 0.02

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
#: E further than this fraction from the material's reference modulus is flagged.
E_REFERENCE_TOLERANCE = 0.30

# The flags that make a test a session outlier (red in the session panel): off the session
# or off its own curve, not a check every test of the session fails.
_OUTLIER_FLAGS = frozenset({"session_dev_t_mad", "session_dev_r_mad", "striker_velocity_m_s", "fbc",
                            "timing_rms", "rms_1w_3w_pct", "toe_strain_pct"})

_STATUS_ORDER = ("saved", "dry-run", "asked", "failed")
_CHECK_CHARS = {"pass": "P", "warn": "W", "fail": "F", "n/a": "-"}
_VERDICT_HEADER = ("t", "verdict", "N_dT", "N_dR", "N_rms1w", "N_rms3w", "op_bound_T", "op_bound_R",
                   "N_toe", "A_toe", "N_E", "A_E", "op_thr", "note")

#: Column groups of the table (key, label); the CSV holds every key, plus :data:`_CSV_EXTRA`.
COLUMN_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    ("Identity", (("test_id", "test"), ("specimen_id", "specimen"), ("material", "material"),
                  ("session", "session"), ("striker_length_mm", "striker mm"),
                  ("striker_velocity_m_s", "v m/s"), ("pulse_shaper", "shaper"))),
    ("Run", (("status", "status"), ("elapsed_s", "time s"))),
    ("Detection", (("start_incident", "I start"), ("start_transmitted", "T start"),
                   ("start_reflected", "R start"), ("detection_source", "params"),
                   ("amp_t_over_i", "T/I"), ("amp_r_over_i", "R/I"))),
    ("Alignment", (("shift_t", "T"), ("shift_r", "R"), ("bounds_t", "box T"), ("bounds_r", "box R"),
                   ("bound_dist_t_pct", "T to bound %"), ("bound_dist_r_pct", "R to bound %"),
                   ("ensemble_std_t", "std T"), ("ensemble_std_r", "std R"),
                   ("member_agreement", "agree"), ("seed", "seed"), ("front_threshold", "t0 thr"),
                   ("shift_source", "source"))),
    ("Session", (("session_dev_t", "dT"), ("session_dev_t_mad", "dT MAD"),
                 ("session_dev_r", "dR"), ("session_dev_r_mad", "dR MAD"))),
    ("Equilibrium", (("fbc", "FBC"), ("timing_rms", "timing RMS"), ("rms_1w_3w_pct", "1w-3w RMS %"))),
    ("Results", (("e_gpa", "E GPa"), ("e_over_ref", "E/ref"), ("yield_mpa", "yield MPa"),
                 ("peak_stress_mpa", "peak MPa"), ("max_strain_pct", "max strain %"),
                 ("plateau_strain_rate", "rate 1/s"), ("toe_strain_pct", "toe %"))),
    ("Checks", (("checks", "1-11"),)),
)
_CSV_EXTRA = ("run_at", "mode", "code_sha", "rules_version", "test_date", "incident_bar",
              "transmission_bar", "striker_bar", "window_source", "search_region", "stored_shift_t",
              "stored_shift_r", "e_ref_gpa", "flow_stress_mpa", "diagnostic_png", "thumbnail_png",
              "errors", "flags")
#: Every CSV column, in order.
CSV_COLUMNS: tuple[str, ...] = tuple(k for _, cols in COLUMN_GROUPS for k, _ in cols) + _CSV_EXTRA

# Decimal places in the table (CSV values keep full precision).
_DECIMALS = {"striker_length_mm": 1, "striker_velocity_m_s": 2, "elapsed_s": 1, "amp_t_over_i": 2,
             "amp_r_over_i": 2, "bound_dist_t_pct": 0, "bound_dist_r_pct": 0, "ensemble_std_t": 1,
             "ensemble_std_r": 1, "front_threshold": 3, "session_dev_t": 0, "session_dev_t_mad": 1,
             "session_dev_r": 0, "session_dev_r_mad": 1, "fbc": 3, "timing_rms": 1, "rms_1w_3w_pct": 1,
             "e_gpa": 1, "e_over_ref": 2, "yield_mpa": 0, "peak_stress_mpa": 0, "max_strain_pct": 1,
             "plateau_strain_rate": 0, "toe_strain_pct": 2}


# ============================================================================
# From the analysis: the summary the service puts on its result
# ============================================================================

def analysis_summary(state: Any, ontology_manager: OntologyManager) -> dict[str, Any]:
    """
    The dashboard's view of one analysis state: identity, settings, results, curves.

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
        ``striker_length_mm``, ``striker_velocity_m_s``, ``material``,
        ``n_samples``, ``amp_t_over_i`` / ``amp_r_over_i``, ``weights``,
        ``k_linear``, ``front_threshold``, the results (``e_gpa``,
        ``e_ref_gpa``, ``yield_mpa``, ``peak_stress_mpa``, ``max_strain``,
        ``plateau_strain_rate``, ``flow_stress_mpa``, ``rms_1w_3w_pct``,
        ``fbc``) and ``curves`` (downsampled to :data:`_CURVE_POINTS`).
        Missing inputs give ``None`` values, never an error.
    """
    from dynamat.mechanical.shpb.pipeline import alignment_weights, form_number
    from dynamat.ontology.query import extract_numeric_value

    conditions = state.equipment_form_data or {}
    align = state.alignment_form_data or {}
    equipment = state.equipment_properties or {}
    specimen = state.specimen_data or {}
    material = specimen.get(_DYN + "hasMaterial")
    out: dict[str, Any] = {
        "test_date": str(conditions.get(_DYN + "hasTestDate") or "")[:10] or None,
        "incident_bar": _local(conditions.get(_DYN + "hasIncidentBar")),
        "transmission_bar": _local(conditions.get(_DYN + "hasTransmissionBar")),
        "striker_bar": _local(conditions.get(_DYN + "hasStrikerBar")),
        "pulse_shaper": _local(conditions.get(_DYN + "hasPulseShaper")),
        "striker_velocity_m_s": extract_numeric_value(conditions.get(_DYN + "hasStrikerVelocity")),
        "striker_length_mm": extract_numeric_value((equipment.get("striker_bar") or {}).get("length")),
        "material": _local(material),
        "n_samples": int(len(state.raw_df)) if state.raw_df is not None else None,
        "weights": alignment_weights(align),
        "k_linear": form_number(align, "hasKLinear"),
        "front_threshold": form_number(align, "hasFrontThreshold"),
    }
    results = state.calculation_results_si or {}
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
    out["e_ref_gpa"] = _reference_modulus_gpa(material, ontology_manager) if material else None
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
        ``None`` for what the curve cannot give.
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
        slope, intercept = np.polyfit(load_e[low:high + 1], load_s[low:high + 1], 1)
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


def _reference_modulus_gpa(material: str, ontology_manager: OntologyManager) -> float | None:
    """The material's ``dyn:hasElasticModulus`` in GPa, or ``None``."""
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
    """Downsampled curves: the aligned I and T + R (positive convention), the 1w / 3w curves."""
    time = _array(results.get("time_windowed"))
    inc, trs = _array(results.get("incident_windowed")), _array(results.get("transmitted_windowed"))
    ref = None if is_elastic else _array(results.get("reflected_windowed"))
    out: dict[str, list[float]] = {}
    if time is not None and inc is not None and trs is not None:
        i_pos = -inc
        tr_pos = -trs + (ref if ref is not None else 0.0)
        span = _span(np.maximum(np.abs(i_pos), np.abs(tr_pos)))
        if span is not None:
            idx = _sample(span)
            out.update(time_us=_round(time[idx] * 1e6), incident=_round(i_pos[idx] * 100),
                       t_plus_r=_round(tr_pos[idx] * 100))
            rate = _array(results.get("strain_rate_1w"))
            if rate is not None and not is_elastic:
                out["strain_rate_1w"] = _round(rate[idx])
    if not is_elastic:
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
        JSON-ready; the per-test inputs of :func:`table_records` (the
        session columns and the flags are worked out at the rebuild).
    """
    from dynamat.mechanical.shpb.core import decision_rules as D
    from dynamat.mechanical.shpb.core import pulse_alignment as PA

    summary = dict(getattr(result, "summary", None) or {})
    checks = getattr(result, "checks", None)
    by_number = {c.number: c for c in checks.results} if checks is not None else {}
    search = getattr(result, "alignment_search", None) or {}
    shift_source = getattr(result, "shift_source", None)
    status = run_status(result)
    if shift_source == "User":
        ensemble_note = "n/a (User)"
    elif getattr(result, "ensemble_spread", None) is not None:
        ensemble_note = None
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
        "detection_source": dict(getattr(result, "detection_source", None) or {}),
        "shifts": _list(getattr(result, "shifts", None)),
        "search_bounds": [list(b) for b in getattr(result, "search_bounds", None) or ()],
        "stored_shifts": _list(getattr(result, "stored_shifts", None)),
        "shift_source": shift_source,
        "search_region": getattr(result, "search_region", None),
        "seed": getattr(result, "seed", None),
        "ensemble_spread": _list(getattr(result, "ensemble_spread", None)),
        "member_agreement": _list(getattr(result, "member_agreement", None)),
        "ensemble_note": ensemble_note,
        "checks": [{"number": c.number, "status": c.status, "title": c.title, "detail": c.detail,
                    "value": c.value} for c in (checks.results if checks is not None else [])],
        "toe_strain": toe.value if toe is not None and toe.status != "n/a" else None,
        "timing_rms": timing.value if timing is not None and timing.status != "n/a" else None,
        "diagnostic_png": _relative(png, report_dir),
        "thumbnail_png": None,
    }


def write_row(row: Mapping[str, Any], report_dir: Path | str) -> Path:
    """
    Write a row file (and its thumbnail) into *report_dir*, atomically.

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
    stem = _stem(row.get("test_id"))
    row = dict(row)
    curves = (row.get("summary") or {}).get("curves") or {}
    if curves:
        thumb = out / f"{stem}{THUMB_SUFFIX}"
        try:
            _plot_thumbnail(curves, bool(row.get("is_elastic")), thumb)
            row["thumbnail_png"] = thumb.name
        except Exception as exc:  # the thumbnail informs; the row is written without it
            logger.warning("Thumbnail for %s not drawn: %s", stem, exc)
    path = out / f"{stem}{ROW_SUFFIX}"
    _atomic_write(path, json.dumps(row, indent=1, default=_json_default))
    return path


def update_dashboard(result: Any, report_dir: Path | str) -> dict[str, Path]:
    """
    Write *result*'s row into *report_dir* and rebuild the directory's CSV and page.

    Parameters
    ----------
    result : SHPBSaveResult
        One analysis (any status).
    report_dir : path-like
        The report directory.

    Returns
    -------
    dict of str to pathlib.Path
        ``row``, ``thumb`` (when drawn), ``csv``, ``index``.
    """
    row = build_row(result, report_dir)
    row_path = write_row(row, report_dir)
    paths = {"row": row_path, **rebuild_dashboard(report_dir)}
    thumb = Path(report_dir) / f"{_stem(row.get('test_id'))}{THUMB_SUFFIX}"
    if thumb.exists():
        paths["thumb"] = thumb
    return paths


# ============================================================================
# The rebuild: every row of a directory -> runs.csv, session PNGs, index.html
# ============================================================================

def read_rows(report_dir: Path | str) -> list[dict[str, Any]]:
    """Every readable row file of *report_dir* (of :data:`ROW_VERSION`), sorted by test ID."""
    rows = []
    for path in sorted(Path(report_dir).glob(f"*{ROW_SUFFIX}")):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:  # a row being written by a parallel run, or damaged
            logger.debug("Dashboard skips %s: %s", path, exc)
            continue
        if isinstance(row, dict) and row.get("row_version") == ROW_VERSION and row.get("test_id"):
            rows.append(row)
    return sorted(rows, key=lambda r: str(r["test_id"]))


def rebuild_dashboard(report_dir: Path | str) -> dict[str, Path]:
    """
    Rebuild ``runs.csv``, the session panels and ``index.html`` from the row files.

    Parameters
    ----------
    report_dir : path-like
        The report directory.

    Returns
    -------
    dict of str to pathlib.Path
        ``csv`` and ``index``.
    """
    out = Path(report_dir)
    rows = read_rows(out)
    records = table_records(rows)
    _atomic_write(out / CSV_FILE, records_to_csv(records))
    panels: dict[str, str] = {}
    for key, members in _sessions(rows).items():
        name = f"session_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:8]}.png"
        try:
            _plot_session(key, members, records, out / name)
            panels[key] = name
        except Exception as exc:  # a panel informs; the page is written without it
            logger.warning("Session panel %s not drawn: %s", key, exc)
    _atomic_write(out / INDEX_FILE, render_html(records, rows, panels))
    return {"csv": out / CSV_FILE, "index": out / INDEX_FILE}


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
    failed or asked run); the CSV joins them as ``key: reason | ...``.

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
        "bound_dist_t_pct": _bound_distance(shifts[0], bounds[0] if bounds else None),
        "bound_dist_r_pct": "n/a" if elastic else _bound_distance(shifts[1], bounds[1] if len(bounds) > 1 else None),
        "ensemble_std_t": note if note else spread[0],
        "ensemble_std_r": "n/a" if elastic else (note if note else spread[1]),
        "member_agreement": note if note else (f"{agreement[0]}/{agreement[1]}" if agreement else ""),
        "seed": row.get("seed"), "front_threshold": s.get("front_threshold"),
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
        "striker_bar": s.get("striker_bar") or "", "window_source": row.get("window_source") or "",
        "search_region": row.get("search_region") or "", "stored_shift_t": stored[0],
        "stored_shift_r": None if elastic else stored[1], "e_ref_gpa": e_ref,
        "flow_stress_mpa": s.get("flow_stress_mpa"), "diagnostic_png": row.get("diagnostic_png") or "",
        "thumbnail_png": row.get("thumbnail_png") or "", "errors": " | ".join(row.get("errors") or []),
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
# The page
# ============================================================================

def render_html(records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
                panels: Mapping[str, str] | None = None) -> str:
    """
    The dashboard page for *records* (:func:`table_records`).

    Parameters
    ----------
    records : sequence of mapping
        The CSV records, flags included.
    rows : sequence of mapping
        The row files (the header's method settings, the check tooltips).
    panels : mapping of str to str or None, optional
        Session key -> session panel PNG (relative).

    Returns
    -------
    str
        A self-contained HTML document.
    """
    by_test = {r["test_id"]: r for r in rows}
    esc = html.escape
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>SHPB run dashboard</title>", f"<style>{_CSS}</style></head><body>",
        "<h1>SHPB run dashboard</h1>", _header(records, rows), _attention(records),
    ]
    sessions = defaultdict(list)
    for record in records:
        sessions[record["session"]].append(record)
    parts.append("<h2>Sessions</h2>")
    for n, (key, members) in enumerate(sessions.items(), start=1):
        flagged = sum(1 for m in members if m["flags"])
        parts.append(f"<details class='session' open><summary><b>S{n}</b> {esc(key)}: {len(members)} test(s), "
                     f"{flagged} flagged</summary>")
        panel = (panels or {}).get(key)
        if panel:
            parts.append(f"<a href='{esc(panel)}'><img class='panel' src='{esc(panel)}' alt='session {n}' "
                         f"loading='lazy'></a>")
        if len(members) < SESSION_MIN_TESTS:
            parts.append(f"<p class='muted'>Fewer than {SESSION_MIN_TESTS} tests: the session columns are "
                         f"not judged.</p>")
        parts.append("</details>")
    session_numbers = {key: n for n, key in enumerate(sessions, start=1)}
    parts.append("<h2>Tests</h2><button type='button' id='export-verdicts'>Export verdicts CSV</button> "
                 "<span class='muted'>verdicts and notes stay in this browser (localStorage) when it allows; "
                 "the export reads them from the page</span>")
    parts.append("<div class='scroll'><table id='runs'><thead><tr>")
    for group, cols in COLUMN_GROUPS:
        parts.append(f"<th colspan='{len(cols)}' class='group'>{esc(group)}</th>")
    parts.append("<th rowspan='2' class='group'>Figure</th><th rowspan='2' class='group'>Verdict</th></tr><tr>")
    for _, cols in COLUMN_GROUPS:
        parts.extend(f"<th>{esc(label)}</th>" for _, label in cols)
    parts.append("</tr></thead><tbody>")
    for record in records:
        parts.append(_table_row(record, by_test.get(record["test_id"], {}), session_numbers))
    parts.append("</tbody></table></div>")
    parts.append(f"<script type='application/json' id='verdict-data'>{_verdict_json(records, rows)}</script>")
    parts.append(f"<script>{_JS}</script></body></html>")
    return "".join(parts)


def _header(records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> str:
    esc = html.escape
    dates = sorted({str(r.get("run_at") or "")[:10] for r in rows if r.get("run_at")})
    shas = sorted({r.get("code_sha") or "unknown" for r in rows})
    rules = sorted({str(r.get("rules_version")) for r in rows})
    weights = Counter(_weights_text((r.get("summary") or {}).get("weights")) for r in rows
                      if (r.get("summary") or {}).get("weights"))
    ensembles = Counter(_ensemble_text(r.get("ensemble") or {}) for r in rows)
    counts = Counter(r.get("status") for r in records)
    total = sum(float(r.get("elapsed_s") or 0.0) for r in rows)
    status = ", ".join(f"<span class='st-{s}'>{counts.get(s, 0)} {s}</span>" for s in _STATUS_ORDER)
    lines = [
        f"<b>{len(records)}</b> tests; {status}",
        f"Run {esc(' .. '.join(dict.fromkeys([dates[0], dates[-1]])) if dates else 'n/a')}; "
        f"code {esc(', '.join(shas))}; rules {esc(', '.join(rules))}; total time {total / 60:.1f} min "
        f"(<a href='{CSV_FILE}'>{CSV_FILE}</a>, the data of this page)",
        "Weights: " + "; ".join(f"{esc(w)} ({n})" for w, n in weights.most_common()) if weights else "Weights: n/a",
        "Ensemble: " + "; ".join(f"{esc(e)} ({n})" for e, n in ensembles.most_common()),
        (f"Flags: shift within {BOUND_NEAR_FRACTION:.0%} of a bound; pass-2 std &gt; {ENSEMBLE_STD_MAX:.0f}; "
         f"fewer than {MIN_AGREEING_MEMBERS} members agreeing; session |dev| &gt; {SESSION_MAD_LIMIT:.0f} MAD "
         f"(scaled, sessions of {SESSION_MIN_TESTS}+); striker velocity &gt; {STRIKER_VELOCITY_TOLERANCE:.0%} "
         f"off the session; toe &gt; {100 * TOE_STRAIN_FLAG:.1f} %; E outside +/-{E_REFERENCE_TOLERANCE:.0%} of "
         f"the reference; any failed check; default detection parameters; a cut window. Hover a red cell for "
         f"its reason."),
    ]
    return "<div class='header'>" + "".join(f"<p>{line}</p>" for line in lines) + "</div>"


def _attention(records: Sequence[Mapping[str, Any]]) -> str:
    flagged = [r for r in records if r["flags"]]
    if not flagged:
        return "<div class='attention ok'><b>Needs attention:</b> none.</div>"
    items = "".join(
        f"<li><a href='#{_anchor(r['test_id'])}'>{html.escape(str(r['test_id']))}</a> "
        f"<span class='st-{r['status']}'>{html.escape(str(r['status']))}</span>: "
        + "; ".join(html.escape(v) for v in r["flags"].values()) + "</li>"
        for r in flagged)
    return f"<div class='attention'><b>Needs attention ({len(flagged)}):</b><ul>{items}</ul></div>"


def _table_row(record: Mapping[str, Any], row: Mapping[str, Any], session_numbers: Mapping[str, int]) -> str:
    esc = html.escape
    flags = record["flags"]
    cells = []
    for _, cols in COLUMN_GROUPS:
        for key, _ in cols:
            if key == "checks":
                title = f" title='{esc(flags[key])}'" if key in flags else ""
                cells.append(f"<td class='checks{' flag' if key in flags else ''}'{title}>{_checks_cell(row)}</td>")
                continue
            value = record.get(key)
            if key == "session":
                text = f"S{session_numbers.get(value, '?')}"
            elif key == "status":
                text = str(value)
            else:
                text = _fmt(key, value)
            classes = [f"st-{value}"] if key == "status" else []
            if key in flags:
                classes.append("flag")
            title = flags.get(key) or (value if key == "session" else None)
            attrs = (f" class='{' '.join(classes)}'" if classes else "") + (f" title='{esc(str(title))}'" if title else "")
            cells.append(f"<td{attrs}>{esc(text)}</td>")
    thumb, diag = record.get("thumbnail_png"), record.get("diagnostic_png")
    inner = (f"<img class='thumb' src='{esc(thumb)}' alt='{esc(str(record['test_id']))}' loading='lazy'>"
             if thumb else ("diagnostic" if diag else ""))
    cells.append(f"<td><a href='{esc(diag)}'>{inner}</a></td>" if diag else f"<td>{inner}</td>")
    test = esc(str(record["test_id"]))
    cells.append(
        f"<td><select class='verdict' data-test='{test}'><option value=''></option>"
        "<option>approve</option><option>reject</option><option>revisit</option></select>"
        f"<input class='note' data-test='{test}' placeholder='note'></td>")
    rowclass = " class='flagged'" if flags else ""
    return f"<tr id='{_anchor(record['test_id'])}'{rowclass}>{''.join(cells)}</tr>"


def _checks_cell(row: Mapping[str, Any]) -> str:
    out = []
    for c in row.get("checks") or []:
        char = _CHECK_CHARS.get(c["status"], "?")
        tip = f"{c['number']}. {c['title']}: {c['status']}" + (f" - {c['detail']}" if c.get("detail") else "")
        out.append(f"<span class='c{char if char != '-' else 'n'}' title='{html.escape(tip)}'>{char}</span>")
    return "".join(out)


def _verdict_json(records: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]]) -> str:
    """The export's fixed columns per test (JSON, safe inside a script element)."""
    by_test = {r["test_id"]: r for r in rows}
    data = []
    for record in records:
        row = by_test.get(record["test_id"], {})
        shifts, stored = row.get("shifts") or [None, None], row.get("stored_shifts") or [None, None]
        data.append({
            "id": record["test_id"], "t": _short_id(record),
            "N_dT": _diff(shifts[0], stored[0]), "N_dR": None if row.get("is_elastic") else _diff(shifts[1], stored[1]),
            "N_rms1w": None, "N_rms3w": None,
            "op_bound_T": _bound_word(record.get("bound_dist_t_pct")),
            "op_bound_R": _bound_word(record.get("bound_dist_r_pct")),
            "N_toe": row.get("toe_strain"), "A_toe": None, "N_E": row.get("timing_rms"), "A_E": None,
            "op_thr": record.get("front_threshold"),
        })
    return json.dumps({"header": list(_VERDICT_HEADER), "rows": data}).replace("</", "<\\/")


# ============================================================================
# Figures (Agg canvas: no pyplot, no global backend)
# ============================================================================

def _figure(width: float, height: float, dpi: int):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width, height), dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def _plot_thumbnail(curves: Mapping[str, Sequence[float]], is_elastic: bool, path: Path) -> None:
    """Three small panels: I vs T + R, the 1-wave / 3-wave curves, the strain rate."""
    fig = _figure(9.0, 2.4, 80)
    axes = fig.subplots(1, 3)
    t = _nan(curves.get("time_us"))
    ax = axes[0]
    if t.size:
        ax.plot(t, _nan(curves.get("incident")), lw=0.9, color="tab:blue", label="I")
        ax.plot(t, _nan(curves.get("t_plus_r")), lw=0.9, color="tab:red", label="T" if is_elastic else "T+R")
        ax.legend(fontsize=6, loc="upper right")
    ax.set_title("strain (%) vs t (us)", fontsize=7)
    ax = axes[1]
    for wave, colour in (("1w", "tab:blue"), ("3w", "tab:orange")):
        if curves.get(f"strain_{wave}"):
            ax.plot(_nan(curves[f"strain_{wave}"]), _nan(curves[f"stress_{wave}"]), lw=0.9, color=colour,
                    label=wave)
    if curves.get("strain_1w"):
        ax.legend(fontsize=6, loc="lower right")
    ax.set_title("stress (MPa) vs strain (%)", fontsize=7)
    ax = axes[2]
    if t.size and curves.get("strain_rate_1w"):
        ax.plot(t, _nan(curves["strain_rate_1w"]), lw=0.9, color="tab:green")
    ax.set_title("1-wave strain rate (1/s)", fontsize=7)
    for ax in axes:
        ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(path)


def _plot_session(key: str, members: Sequence[Mapping[str, Any]], records: Sequence[Mapping[str, Any]],
                  path: Path) -> None:
    """One session: curves overlaid, T / R shifts vs shot order with median +/- 3 MAD, E and flow vs rate.

    Red marks the session's outliers (:data:`_OUTLIER_FLAGS`), not every
    flag: a check failing on the whole session (a catalog gauge distance)
    would colour every curve.
    """
    flagged = {r["test_id"] for r in records if set(r["flags"]) & _OUTLIER_FLAGS}
    members = sorted(members, key=lambda r: str(r["test_id"]))
    fig = _figure(12.0, 7.0, 80)
    axes = fig.subplots(2, 2)
    fig.suptitle(key, fontsize=9)
    ax = axes[0, 0]
    for row in members:
        c = (row.get("summary") or {}).get("curves") or {}
        if c.get("strain_1w"):
            bad = row["test_id"] in flagged
            ax.plot(_nan(c["strain_1w"]), _nan(c["stress_1w"]), lw=1.2 if bad else 0.8,
                    color="tab:red" if bad else "tab:blue", alpha=0.9 if bad else 0.5,
                    label=_short_name(row["test_id"]) if bad else None)
    if any(row["test_id"] in flagged for row in members):
        ax.legend(fontsize=6)
    ax.set_title("1-wave stress (MPa) vs strain (%); session outliers red", fontsize=8)
    order = np.arange(1, len(members) + 1)
    names = [_short_name(r["test_id"]) for r in members]
    for ax, axis, label in ((axes[0, 1], 0, "T"), (axes[1, 0], 1, "R")):
        values = [None if r.get("is_elastic") and axis == 1 else (r.get("shifts") or [None, None])[axis]
                  for r in members]
        y = np.array([np.nan if v is None else float(v) for v in values])
        ax.plot(order, y, "o-", color="tab:blue", ms=4, lw=0.8)
        spread = session_spread(values, _SHIFT_MAD_FLOOR)
        if spread is not None:
            med, mad = spread
            ax.axhline(med, color="k", lw=0.8)
            ax.axhspan(med - SESSION_MAD_LIMIT * mad, med + SESSION_MAD_LIMIT * mad, color="tab:gray", alpha=0.2)
        for x, v, name in zip(order, y, names):
            if np.isfinite(v) and name in {_short_name(t) for t in flagged}:
                ax.plot([x], [v], "o", color="tab:red", ms=6)
        ax.set_xticks(order)
        ax.set_xticklabels(names, rotation=60, fontsize=6)
        ax.set_title(f"{label} shift (samples) vs shot order; median +/- {SESSION_MAD_LIMIT:.0f} MAD", fontsize=8)
    ax = axes[1, 1]
    rate = np.array([_num((r.get("summary") or {}).get("plateau_strain_rate")) for r in members])
    e = np.array([_num((r.get("summary") or {}).get("e_gpa")) for r in members])
    flow = np.array([_num((r.get("summary") or {}).get("flow_stress_mpa")) for r in members])
    ax.plot(rate, e, "s", color="tab:purple", label="E (GPa)")
    ax.set_xlabel("plateau strain rate (1/s)", fontsize=7)
    ax.set_ylabel("E (GPa)", fontsize=7, color="tab:purple")
    twin = ax.twinx()
    twin.plot(rate, flow, "o", color="tab:green", label="flow stress (MPa)")
    twin.set_ylabel("flow stress (MPa)", fontsize=7, color="tab:green")
    twin.tick_params(labelsize=6)
    ax.set_title("E and flow stress vs strain rate", fontsize=8)
    for ax in axes.flat:
        ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.6)
    fig.savefig(path)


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
        os.replace(tmp, path)
    except PermissionError as exc:  # Windows: another run replacing it this instant; its rebuild wins
        logger.warning("%s not replaced (%s); the next rebuild writes it", path, exc)
        tmp.unlink(missing_ok=True)


def _local(value: Any) -> str | None:
    if value in (None, ""):
        return None
    text = str(value)
    return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]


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


def _num(value: Any) -> float:
    number = _finite(value)
    return np.nan if number is None else number


def _nan(values: Sequence[float | None] | None) -> np.ndarray:
    return np.array([np.nan if v is None else v for v in (values or [])], dtype=float)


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


def _bound_word(dist: Any) -> str:
    if dist == "pinned":
        return "pinned"
    if isinstance(dist, (int, float)):
        return "on bound" if dist < 100 * BOUND_NEAR_FRACTION else "inside"
    return ""


def _detection_summary(sources: Mapping[str, str], window_source: str | None) -> str:
    if window_source == "User":
        return "user"
    values = list(dict.fromkeys(sources.values()))
    if len(values) == 1:
        return values[0]
    return ", ".join(f"{p[0].upper()}: {s}" for p, s in sources.items())


def _diff(a: Any, b: Any) -> int | None:
    return None if a is None or b is None else int(a) - int(b)


def _fmt(key: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)) and key in _DECIMALS:
        return f"{value:.{_DECIMALS[key]}f}"
    return str(value)


def _weights_text(weights: Mapping[str, float] | None) -> str:
    return ", ".join(f"{k} {v:g}" for k, v in (weights or {}).items() if v)


def _ensemble_text(ensemble: Mapping[str, Any]) -> str:
    return (f"pass 1 {ensemble.get('pass1_runs')} seeds, pass 2 {ensemble.get('pass2_runs')} seeds, "
            f"popsize {ensemble.get('popsize')}, agreement +/-{ensemble.get('agreement_samples')} samples")


def _stem(test_id: Any) -> str:
    return str(test_id or "unknown").replace("-", "_")


def _anchor(test_id: Any) -> str:
    return "t-" + "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in str(test_id))


def _short_name(test_id: Any) -> str:
    text = str(test_id).replace("DYNML_", "").replace("DYNML-", "").replace("_SHPBTest", "")
    return text.replace("-", "_")


def _short_id(record: Mapping[str, Any]) -> str:
    """The verdict file's ``t``: ``SS316_0023`` (the specimen ID without ``DYNML-``), else the test ID."""
    if record.get("specimen_id"):
        return _short_name(record["specimen_id"])
    return str(record["test_id"])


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


_CSS = """
body{font:13px system-ui,-apple-system,Segoe UI,sans-serif;margin:16px;background:#fff;color:#111}
h1{font-size:20px;margin:0 0 8px}h2{font-size:16px;margin:18px 0 6px}
.header p{margin:2px 0}.muted{color:#666}
.attention{border:1px solid #e0a0a0;background:#fdf1f1;padding:6px 10px;margin:10px 0;max-height:320px;overflow:auto}
.attention.ok{border-color:#9fd3a8;background:#eef8f0}.attention ul{margin:4px 0 0 18px;padding:0}
.session{margin:4px 0}.session summary{cursor:pointer}img.panel{max-width:100%;height:auto;margin:4px 0}
.scroll{overflow-x:auto;max-width:100%}
table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:2px 5px;font-size:12px;white-space:nowrap;
vertical-align:middle}th{background:#f2f2f2;position:sticky;top:0}th.group{background:#e4e8ee}
td.flag{background:#f8c9c9}tr.flagged td:first-child{border-left:4px solid #c0392b}
td.checks span{font-family:ui-monospace,Consolas,monospace;font-weight:600;padding:0 1px;cursor:help}
.cP{color:#1e7b34}.cW{color:#a66b00;background:#fff3cd}.cF{color:#fff;background:#c0392b}.cn{color:#999}
img.thumb{width:420px;height:auto;display:block}
.st-saved{color:#1e7b34}.st-dry-run{color:#1f5fa8}.st-asked{color:#a66b00}.st-failed{color:#c0392b;font-weight:600}
select.verdict{font-size:12px}input.note{width:140px;font-size:12px;margin-left:4px}
button{font-size:12px;margin:6px 0}
"""

_JS = r"""
(function () {
  var KEY = 'dynamat-shpb-verdicts:' + location.pathname;
  var stored = {};
  try { stored = JSON.parse(window.localStorage.getItem(KEY) || '{}') || {}; } catch (e) { stored = {}; }
  function save() {
    try { window.localStorage.setItem(KEY, JSON.stringify(stored)); } catch (e) { /* no storage */ }
  }
  function entry(test) { if (!stored[test]) { stored[test] = {verdict: '', note: ''}; } return stored[test]; }
  var selects = document.querySelectorAll('select.verdict');
  var notes = document.querySelectorAll('input.note');
  Array.prototype.forEach.call(selects, function (el) {
    var test = el.getAttribute('data-test');
    if (stored[test] && stored[test].verdict) { el.value = stored[test].verdict; }
    el.addEventListener('change', function () { entry(test).verdict = el.value; save(); });
  });
  Array.prototype.forEach.call(notes, function (el) {
    var test = el.getAttribute('data-test');
    if (stored[test] && stored[test].note) { el.value = stored[test].note; }
    el.addEventListener('input', function () { entry(test).note = el.value; save(); });
  });
  function cell(v) {
    if (v === null || v === undefined) { return ''; }
    var s = String(v);
    return /[",\n\r]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  function value(selector, test) {
    var el = document.querySelector(selector + '[data-test="' + test + '"]');
    return el ? el.value : '';
  }
  function exportCsv() {
    var data = JSON.parse(document.getElementById('verdict-data').textContent);
    var lines = [data.header.join(',')];
    data.rows.forEach(function (r) {
      var row = data.header.map(function (h) {
        if (h === 'verdict') { return cell(value('select.verdict', r.id)); }
        if (h === 'note') { return cell(value('input.note', r.id)); }
        return cell(r[h]);
      });
      lines.push(row.join(','));
    });
    var text = lines.join('\n') + '\n';
    var name = 'user_verdicts_' + new Date().toISOString().slice(0, 10) + '.csv';
    try {
      var url = URL.createObjectURL(new Blob([text], {type: 'text/csv'}));
      var a = document.createElement('a');
      a.href = url; a.download = name; document.body.appendChild(a); a.click();
      setTimeout(function () { URL.revokeObjectURL(url); a.remove(); }, 0);
    } catch (e) {
      window.open('data:text/csv;charset=utf-8,' + encodeURIComponent(text));
    }
  }
  var button = document.getElementById('export-verdicts');
  if (button) { button.addEventListener('click', exportCsv); }
})();
"""
