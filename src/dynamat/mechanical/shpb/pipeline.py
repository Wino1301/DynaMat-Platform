"""
The SHPB analysis pipeline, without the GUI: one state, one set of stages.

Role
----
The wizard runs an SHPB analysis page by page, each page reading its
parameters from an ontology form and writing its results onto the
wizard's ``SHPBAnalysisState``.  Headless callers run the same stages
here, on :class:`AnalysisState`, which carries the same attributes
(every name the wizard's state uses that the stages, the
:class:`~dynamat.mechanical.shpb.io.TestTTLLoader`, the metrics bridge
and the test-record writer read):

1. :func:`detect_windows` -- :class:`PulseDetector` with each pulse's
   ``dyn:PulseDetectionParams`` form data;
2. :func:`segment_pulses` -- :meth:`PulseDetector.segment` with the
   ``dyn:SegmentationParams`` form data, keeping each segment's raw
   offset;
3. :func:`apply_stored_shifts` or :func:`search_shifts` -- the stored
   shift pair, or the seeded search;
4. :func:`calculate` -- :func:`build_calculator` and the calculator,
   results in display units and in SI, as the results page keeps them;
5. :func:`evaluate_metrics` -- the DQV trust card (specimen tests).

Parameters are read from the form-data dicts exactly as the wizard
stores them (property-URI keys, ``qudt:QuantityValue`` dicts for
measurements), so a test written by the wizard replays here unchanged.
:mod:`dynamat.mechanical.shpb.regenerate` (stored windows and shifts,
``processed/`` only) and :mod:`dynamat.services.shpb_tests` (a new
analysis) both run on it.

Ontology Terms
--------------
- ``dyn:PulseDetectionParams`` -- ``dyn:hasPulsePoints`` /
  ``dyn:hasKTrials`` / ``dyn:hasDetectionPolarity`` /
  ``dyn:hasMinSeparation`` / ``dyn:hasDetectionLowerBound`` /
  ``dyn:hasDetectionUpperBound`` / ``dyn:hasSelectionMetric`` /
  ``dyn:hasStartIndex`` / ``dyn:hasEndIndex``
- ``dyn:SegmentationParams`` -- ``dyn:hasSegmentPoints`` /
  ``dyn:hasSegmentThreshold`` / ``dyn:hasSegmentSignTolerance``
- ``dyn:AlignmentParams`` -- the shifts, bounds, weights, seed,
  ``dyn:hasFrontThreshold`` / ``dyn:hasFrontIndex``
- ``dyn:hasSamplingInterval`` -- the time base (us on the state)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core` -- every computation
- :mod:`dynamat.mechanical.shpb.io` -- calculator builder, series
  metadata, the TTL loader
- :mod:`dynamat.mechanical.shpb.metrics` -- the trust card
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .core import PulseAligner, PulseDetector
from .io import build_calculator
from .io.sampling import measure_sampling_interval

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"

#: Calculator output keys -> the semantic names written to ``processed/``.
#: Must match ``results_page._calculate_results`` and what ``reprocess``
#: reads back.
WINDOWED_RENAME: dict[str, str] = {
    'time': 'time_windowed',
    'incident': 'incident_windowed',
    'transmitted': 'transmitted_windowed',
    'reflected': 'reflected_windowed',
}

#: Which raw channel each pulse is detected on.  The reflected wave travels
#: back up the incident bar, so it is recorded by the incident gauge.
PULSE_SOURCE_CHANNEL: dict[str, str] = {
    'incident': 'incident',
    'reflected': 'incident',
    'transmitted': 'transmitted',
}

SPECIMEN_PULSES: tuple[str, ...] = ('incident', 'transmitted', 'reflected')
ELASTIC_PULSES: tuple[str, ...] = ('incident', 'transmitted')

# Fallbacks only for TTLs that predate a parameter (the form always has one).
_DEFAULT_PULSE_POINTS = 15000
_DEFAULT_K_TRIALS = "6000,4000,2000"

# Time-unit local name -> milliseconds, the unit PulseAligner works in.
_TO_MS = {
    'SEC': 1e3, 'MilliSEC': 1.0, 'MicroSEC': 1e-3, 'NanoSEC': 1e-6,
}

# Past this ratio the stored `hasSamplingInterval` is not a rounding of the
# real spacing but a different quantity — in practice a pre-migration literal
# recorded in the wrong unit (12.5 μs where 0.0125 μs was meant, a factor of
# 1000).  Below it, the stored value is a lossy copy of the same number and is
# what the archive was computed from, so it wins.  See `resolve_dt_ms`.
_DT_UNUSABLE_RATIO = 100.0

# Warn — but still prefer the stored literal — past this much disagreement.
_DT_DISAGREEMENT_RATIO = 1.01


@dataclass
class AnalysisState:
    """
    Headless SHPB analysis state.

    The attribute surface of the wizard's ``SHPBAnalysisState`` that the
    pipeline stages, :class:`~dynamat.mechanical.shpb.io.TestTTLLoader`
    (it satisfies ``SHPBStateLike``), the metrics bridge and the
    test-record writer (:mod:`dynamat.mechanical.shpb.io.record_writer`)
    read and write.  Deliberately not the wizard's class: that lives in
    the GUI package, and importing it here would invert the layering.
    """

    # -- identity --------------------------------------------------------
    test_id: str | None = None
    specimen_id: str | None = None
    specimen_uri: str | None = None
    specimen_data: dict[str, Any] | None = None
    is_elastic: bool = False

    # -- raw signal (TestTTLLoader / caller) ------------------------------
    raw_df: pd.DataFrame | None = None
    csv_file_path: Path | None = None
    total_samples: int | None = None
    column_mapping: dict[str, str] = field(default_factory=dict)
    unit_mapping: dict[str, dict[str, str]] = field(default_factory=dict)
    gauge_mapping: dict[str, str | None] = field(default_factory=dict)
    sampling_interval: float | None = None       # microseconds (μs)
    raw_file_metadata: dict[str, Any] | None = None
    daq_config: dict[str, dict[str, Any]] | None = None

    # -- per-stage form data ----------------------------------------------
    equipment_form_data: dict[str, Any] | None = None
    detection_form_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    segmentation_form_data: dict[str, Any] | None = None
    alignment_form_data: dict[str, Any] | None = None
    metrics_form_data: dict[str, Any] | None = None
    equilibrium_form_data: dict[str, Any] | None = None
    export_form_data: dict[str, Any] | None = None
    _loaded_from_previous: bool = False
    loaded_test_ttl: Path | None = None

    # -- computed ---------------------------------------------------------
    raw_dt_ms: float | None = None
    """Sample spacing measured off the raw time column, in milliseconds."""
    equipment_properties: dict[str, Any] | None = None
    pulse_characteristics: dict[str, Any] | None = None
    pulse_windows: dict[str, tuple] = field(default_factory=dict)
    segmented_pulses: dict[str, np.ndarray] = field(default_factory=dict)
    centering_shifts: dict[str, int] = field(default_factory=dict)
    segment_raw_starts: dict[str, int] = field(default_factory=dict)
    aligned_pulses: dict[str, np.ndarray | None] = field(default_factory=dict)
    time_vector: np.ndarray | None = None
    calculation_results: dict[str, Any] | None = None
    calculation_results_si: dict[str, Any] | None = None
    metrics_result: Any | None = None

    # -- record bookkeeping (test-record writer) ---------------------------
    raw_series_uris: dict[str, str] = field(default_factory=dict)
    windowed_series_uris: dict[str, str] = field(default_factory=dict)
    processed_series_uris: dict[str, str] = field(default_factory=dict)
    processed_file_uri: str | None = None
    page_graphs: dict[str, Any] = field(default_factory=dict)
    exported_file_path: Path | None = None

    # -- accessors shared with SHPBAnalysisState ---------------------------

    def get_raw_signal(self, signal_type: str) -> np.ndarray | None:
        """The raw channel holding *signal_type* (the reflected pulse rides on the incident bar)."""
        channel = PULSE_SOURCE_CHANNEL.get(signal_type, signal_type)
        column = resolve_raw_column(self.raw_df, channel, self.column_mapping)
        return None if column is None else self.raw_df[column].to_numpy()

    def get_equipment_value(self, property_name: str) -> Any:
        """``equipment_form_data`` value of ``dyn:<property_name>``."""
        return (self.equipment_form_data or {}).get(f"{DYN_NS}{property_name}")

    def get_segmentation_param(self, property_name: str) -> Any:
        """``segmentation_form_data`` value of ``dyn:<property_name>``."""
        return (self.segmentation_form_data or {}).get(f"{DYN_NS}{property_name}")

    def get_alignment_param(self, property_name: str) -> Any:
        """``alignment_form_data`` value of ``dyn:<property_name>``."""
        return (self.alignment_form_data or {}).get(f"{DYN_NS}{property_name}")

    def has_metrics(self) -> bool:
        """``True`` once the trust card was evaluated."""
        return self.metrics_result is not None

    def get_metric(self, metric_name: str) -> Any:
        """One ``MetricValue`` of the trust card, or ``None``."""
        if self.metrics_result is None:
            return None
        return self.metrics_result.metrics.get(metric_name)


# ----------------------------------------------------------------------
# Parameter extraction (form-data dicts as the wizard stores them)
# ----------------------------------------------------------------------

def local_name(value: Any) -> str:
    """Local name of a URI-ish value; ``''`` for None."""
    return str(value or "").rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def polarity_of(value: Any) -> str:
    """``dyn:TensilePolarity`` / ``'tensile'`` -> ``'tensile'``, else ``'compressive'``."""
    return "tensile" if "tensile" in local_name(value).lower() else "compressive"


def metric_of(value: Any) -> str:
    """``dyn:PeakMetric`` / ``'peak'`` -> ``'peak'``, else ``'median'``."""
    return "peak" if "peak" in local_name(value).lower() else "median"


def k_trials_of(value: Any) -> tuple:
    """Parse the stored k-trial list (``"6000,4000,2000"``)."""
    if isinstance(value, (list, tuple)):
        return tuple(float(v) for v in value)
    text = str(value or _DEFAULT_K_TRIALS)
    out = []
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if part:
            try:
                out.append(float(part))
            except ValueError:
                logger.warning("Unparseable k-trial %r — ignored", part)
    return tuple(out) or tuple(float(v) for v in _DEFAULT_K_TRIALS.split(","))


def form_number(props: dict[str, Any], name: str, default=None):
    """A numeric form value, unwrapping a QuantityValue dict."""
    value = props.get(f"{DYN_NS}{name}", default)
    if isinstance(value, dict):
        value = value.get("value", default)
    return value


def as_int(value):
    """``int(value)``, or ``None`` for ``None``."""
    return int(value) if value is not None else None


def resolve_raw_column(
    raw_df: pd.DataFrame, channel: str, column_mapping: dict[str, str],
) -> str | None:
    """The column in ``raw_df`` holding *channel*, or ``None``.

    Resolution order — **canonical name first**:

    1. The canonical name itself (``time`` / ``incident`` / ``transmitted``).
       ``export_page`` renames the imported frame to these before writing
       ``raw/``, and ``CSVDataHandler.validate_structure`` rejects anything
       else, so every stored raw CSV uses them.
    2. A case-insensitive match, for hand-edited files.
    3. ``dyn:hasColumnName`` from the TTL, as a last resort.

    ``column_mapping`` records what the column was called **in the operator's
    original DAQ export** (``Channel A``, ``Time``) — it is provenance about
    the source file, not a key into the normalised copy.  Treating it as a
    lookup key fails on every test imported from a DAQ that did not already
    use the canonical names: 53 of 157 specimens in the synced tree, among
    them all 24 AL6061T6.

    Parameters
    ----------
    raw_df : pandas.DataFrame
        The stored ``raw/`` frame. ``None`` is tolerated and yields ``None``.
    channel : str
        Canonical channel name — ``'time'``, ``'incident'`` or ``'transmitted'``.
    column_mapping : dict of str to str
        Canonical name → the operator's original DAQ column name. Provenance
        about the source export, consulted only as the last resort above.

    Returns
    -------
    str or None
        The matching column label in ``raw_df``, or ``None`` when no stage of
        the resolution order matches.
    """
    if raw_df is None:
        return None
    columns = list(raw_df.columns)

    if channel in columns:
        return channel

    lowered = {str(c).strip().lower(): c for c in columns}
    if channel in lowered:
        return lowered[channel]

    mapped = (column_mapping or {}).get(channel)
    if mapped and mapped in columns:
        return mapped
    if mapped and str(mapped).strip().lower() in lowered:
        return lowered[str(mapped).strip().lower()]
    return None


def segment_points(state: AnalysisState) -> int:
    """Points per centred pulse segment, from wherever the TTL records it.

    ``dyn:hasSegmentPoints`` (on ``SegmentationParams``) is the current
    home.  Older exports record the same quantity — both are documented as
    the ``n_points`` parameter — as ``dyn:hasCenteredSegmentPoints`` on
    ``AlignmentParams``, and 16 specimens in the synced tree carry only that
    one.  Reading just the current predicate silently fell through to the
    15000 default against a stored 25000, which would have truncated a
    25000-row archive by 40% on a ``--force`` rewrite: the parameter was
    there all along, under the older name.
    """
    seg = state.segmentation_form_data or {}
    stored = form_number(seg, "hasSegmentPoints")
    if stored is None:
        stored = form_number(state.alignment_form_data or {}, "hasCenteredSegmentPoints")
        if stored is not None:
            logger.debug(
                "Segment length taken from dyn:hasCenteredSegmentPoints (%s) "
                "— this TTL predates dyn:hasSegmentPoints", stored,
            )
    if stored is None:
        logger.warning(
            "No segment length on the test TTL — falling back to %d, which "
            "will not match an archive segmented at any other length",
            _DEFAULT_PULSE_POINTS,
        )
        return _DEFAULT_PULSE_POINTS
    return int(stored)


def stored_windows(state: AnalysisState, pulses=SPECIMEN_PULSES) -> dict[str, tuple[int, int]]:
    """The windows the detection form data records (``dyn:hasStartIndex`` / ``dyn:hasEndIndex``)."""
    out: dict[str, tuple[int, int]] = {}
    for pulse in pulses:
        det = state.detection_form_data.get(pulse) or {}
        start, end = as_int(form_number(det, "hasStartIndex")), as_int(form_number(det, "hasEndIndex"))
        if start is not None and end is not None:
            out[pulse] = (start, end)
    return out


# ----------------------------------------------------------------------
# Time base
# ----------------------------------------------------------------------

def measure_raw_dt_ms(
    raw_df: pd.DataFrame, time_column: str | None, series_unit: str | None,
) -> float | None:
    """Sample spacing measured off the raw time column, in milliseconds.

    Delegates to
    :func:`~dynamat.mechanical.shpb.io.sampling.measure_sampling_interval` —
    the one estimator the wizard also writes through, so the value persisted
    to ``dyn:hasSamplingInterval`` and the value replayed from it cannot
    diverge.  See that module for why it is the endpoint span rather than
    ``median(diff(t))``.

    ``series_unit`` is the ``dyn:hasSeriesUnit`` declared for that column; an
    unrecognised or absent unit falls back to milliseconds, the wizard's
    convention.

    Parameters
    ----------
    raw_df : pandas.DataFrame
        The stored ``raw/`` frame. ``None`` yields ``None``.
    time_column : str or None
        Label of the time column within ``raw_df``, as resolved by
        :func:`resolve_raw_column`.
    series_unit : str or None
        The column's ``dyn:hasSeriesUnit`` URI. Unrecognised or absent units
        are assumed to be milliseconds and logged at warning level.

    Returns
    -------
    float or None
        Sample spacing in milliseconds, or ``None`` when the column is absent
        or the estimator cannot produce a finite positive spacing.
    """
    if raw_df is None or not time_column or time_column not in raw_df.columns:
        return None
    time = pd.to_numeric(raw_df[time_column], errors="coerce").to_numpy()
    step = measure_sampling_interval(time)
    if step is None:
        return None

    local = local_name(series_unit)
    factor = _TO_MS.get(local)
    if factor is None:
        if local:
            logger.warning(
                "Unrecognised raw time unit %r — assuming milliseconds", local,
            )
        factor = 1.0
    return step * factor


def resolve_dt_ms(state: AnalysisState) -> float:
    """Sample spacing for the aligned time axis, in milliseconds.

    Prefers ``dyn:hasSamplingInterval`` (``state.sampling_interval``),
    with the raw time column (``state.raw_dt_ms``) as a **guard** rather
    than as the primary source.

    A replay reproduces an archive, and the archive is what the wizard
    computed.  On the re-analysis path the wizard reads its time base from
    ``state.sampling_interval``, which on a reload comes straight off this
    literal — so the literal, rounding and all, is precisely what produced
    the stored ``processed/`` files.  Substituting a more accurate value
    makes the output *more correct* and *less reproducible*.

    The measured value still decides two cases:

    - **No literal.**  Nothing else to use.
    - **Disagreement past** :data:`_DT_UNUSABLE_RATIO`.  A ~1000x gap is not
      a rounding of the same number but a pre-migration literal recorded in
      the wrong unit; 21 specimens in the synced tree carry one.  Those
      archives were written before the literal was (mis)persisted, so the
      measurement is both the correct and the reproducing choice.

    A smaller disagreement is logged and left alone.  It is real — the stored
    literal is a 2-significant-figure copy, so a 1.25e-05 ms spacing persists
    as 0.013 μs and biases every time-integrated column (strain,
    displacement, absorbed energy, adiabatic temperature rise) by +4% —
    but it is baked into the archive and correcting it is a re-export, not a
    regeneration.  Stress and strain *rate* do not integrate over ``dt`` and
    are unaffected, which is why the bias hides.
    """
    stored_ms = (
        float(state.sampling_interval) * 1e-3
        if state.sampling_interval else None
    )
    measured_ms = state.raw_dt_ms

    if stored_ms is None:
        if measured_ms is None:
            raise ValueError(
                "no usable time base: the raw time column is unreadable and "
                "the TTL carries no dyn:hasSamplingInterval"
            )
        logger.info(
            "No dyn:hasSamplingInterval — using the raw time column "
            "(%.6g ms)", measured_ms,
        )
        return measured_ms

    if measured_ms is None:
        logger.warning(
            "Raw time column unmeasurable — using the stored sampling "
            "interval (%.6g ms) unverified", stored_ms,
        )
        return stored_ms

    ratio = max(stored_ms, measured_ms) / min(stored_ms, measured_ms)
    if ratio > _DT_UNUSABLE_RATIO:
        logger.warning(
            "dyn:hasSamplingInterval (%.6g ms) disagrees with the raw time "
            "column (%.6g ms) by %.4gx — too large to be rounding, treating "
            "the literal as a wrong-unit artefact and using the raw column",
            stored_ms, measured_ms, ratio,
        )
        return measured_ms
    if ratio > _DT_DISAGREEMENT_RATIO:
        logger.warning(
            "dyn:hasSamplingInterval (%.6g ms) differs from the raw time "
            "column (%.6g ms) by %.4gx — using the stored literal, which is "
            "what the archive was computed from.  Time-integrated columns "
            "carry this %.1f%% bias; fix by re-exporting, not regenerating.",
            stored_ms, measured_ms, ratio, 100.0 * (ratio - 1.0),
        )
    return stored_ms


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------

def _signal(state: AnalysisState, pulse: str) -> np.ndarray:
    channel = PULSE_SOURCE_CHANNEL[pulse]
    column = resolve_raw_column(state.raw_df, channel, state.column_mapping)
    if column is None:
        raise ValueError(
            f"raw column for {channel!r} missing from the CSV "
            f"(columns: {list(state.raw_df.columns) if state.raw_df is not None else []})"
        )
    return state.raw_df[column].to_numpy()


def detect_windows(state: AnalysisState, pulses) -> dict[str, tuple[int, int]]:
    """Run :class:`PulseDetector` per pulse with its detection form data.

    Parameters
    ----------
    state : AnalysisState
        Needs ``raw_df`` and ``detection_form_data[pulse]``.
    pulses : iterable of str
        Pulse names (``incident`` / ``transmitted`` / ``reflected``).

    Returns
    -------
    dict of str to (int, int)
        The detected windows (not written to the state: the caller
        decides, e.g. after comparing with the stored ones).

    Raises
    ------
    ValueError
        A pulse has no detection parameters or its raw column is missing.
    RuntimeError
        :meth:`PulseDetector.find_window` found nothing.
    """
    out: dict[str, tuple[int, int]] = {}
    for pulse in pulses:
        det = state.detection_form_data.get(pulse)
        if not det:
            raise ValueError(f"no detection parameters for the {pulse} pulse")
        min_sep = form_number(det, "hasMinSeparation")
        detector = PulseDetector(
            pulse_points=int(form_number(det, "hasPulsePoints", _DEFAULT_PULSE_POINTS)),
            k_trials=k_trials_of(det.get(f"{DYN_NS}hasKTrials")),
            polarity=polarity_of(det.get(f"{DYN_NS}hasDetectionPolarity")),
            min_separation=int(min_sep) if min_sep is not None else None,
        )
        window = detector.find_window(
            _signal(state, pulse),
            lower_bound=as_int(form_number(det, "hasDetectionLowerBound")),
            upper_bound=as_int(form_number(det, "hasDetectionUpperBound")),
            metric=metric_of(det.get(f"{DYN_NS}hasSelectionMetric")),
        )
        out[pulse] = (int(window[0]), int(window[1]))
    return out


def segment_pulses(state: AnalysisState, pulses) -> None:
    """Segment each pulse at ``state.pulse_windows[pulse]``.

    Writes ``segmented_pulses``, ``centering_shifts`` and
    ``segment_raw_starts`` (each segment's raw offset,
    :attr:`Segment.raw_start`).
    """
    seg = state.segmentation_form_data or {}
    n_points = segment_points(state)
    thresh_ratio = float(form_number(seg, "hasSegmentThreshold", 0.01))
    sign_tolerance = float(form_number(seg, "hasSegmentSignTolerance", 0.0) or 0.0)

    for pulse in pulses:
        det = state.detection_form_data.get(pulse) or {}
        polarity = polarity_of(det.get(f"{DYN_NS}hasDetectionPolarity"))
        window = state.pulse_windows.get(pulse)
        if window is None:
            raise ValueError(f"no window for the {pulse} pulse")
        detector = PulseDetector(
            pulse_points=int(form_number(det, "hasPulsePoints", _DEFAULT_PULSE_POINTS)),
            polarity=polarity,
        )
        result = detector.segment(
            _signal(state, pulse), window, n_points,
            polarity=polarity, thresh_ratio=thresh_ratio, sign_tolerance=sign_tolerance,
        )
        state.segmented_pulses[pulse] = result.data
        state.centering_shifts[pulse] = result.centering_shift
        state.segment_raw_starts[pulse] = result.raw_start


def _finish_alignment(state: AnalysisState, inc, trs, ref, dt_ms: float) -> int:
    """Store the aligned pulses and the t = 0 time axis; return the front index."""
    state.aligned_pulses = {'incident': inc, 'transmitted': trs}
    if not state.is_elastic:
        state.aligned_pulses['reflected'] = ref
    align_form = state.alignment_form_data or {}
    front_thresh = form_number(align_form, "hasFrontThreshold")
    kwargs = {} if front_thresh is None else {'front_thresh': float(front_thresh)}
    time_aligned, front_idx = PulseAligner.compute_aligned_time(inc, dt_ms, **kwargs)
    state.time_vector = time_aligned
    return int(front_idx)


def apply_stored_shifts(state: AnalysisState, dt_ms: float | None = None) -> None:
    """Apply the **stored** shifts and rebuild the aligned time axis.

    :meth:`PulseAligner.align` is never called here: a stored analysis
    replays exactly (see :func:`search_shifts` for a new one).

    Parameters
    ----------
    state : AnalysisState
        Needs the segments and ``dyn:hasTransmittedShiftValue`` (and
        ``dyn:hasReflectedShiftValue``) in ``alignment_form_data``.
    dt_ms : float or None, optional
        Time step in ms; ``None`` resolves it with :func:`resolve_dt_ms`.

    Raises
    ------
    ValueError
        No stored transmitted shift, or no usable time base.
    """
    align_form = state.alignment_form_data or {}
    shift_t = as_int(form_number(align_form, "hasTransmittedShiftValue"))
    shift_r = as_int(form_number(align_form, "hasReflectedShiftValue")) or 0
    if shift_t is None:
        raise ValueError(
            "no stored dyn:hasTransmittedShiftValue — refusing to re-run the "
            "stochastic alignment search"
        )
    inc, trs, ref = PulseAligner.apply_shifts(
        state.segmented_pulses['incident'], state.segmented_pulses['transmitted'],
        state.segmented_pulses.get('reflected'), shift_t=shift_t, shift_r=shift_r,
    )
    _finish_alignment(state, inc, trs, ref, resolve_dt_ms(state) if dt_ms is None else dt_ms)


def search_shifts(
    state: AnalysisState,
    *,
    bounds_t: tuple[int, int],
    bounds_r: tuple[int, int],
    seed: int,
    dt_ms: float | None = None,
) -> tuple[int, int]:
    """Run the seeded shift search with the alignment form data's weights.

    Parameters
    ----------
    state : AnalysisState
        Needs the segments, ``equipment_properties`` (incident bar wave
        speed) and ``alignment_form_data`` (k-linear, the six weights,
        the front threshold).
    bounds_t, bounds_r : tuple of (int, int)
        Search bounds.
    seed : int
        Search seed (stored as ``dyn:hasAlignmentSeed``).
    dt_ms : float or None, optional
        Time step in ms; ``None`` resolves it with :func:`resolve_dt_ms`.

    Returns
    -------
    tuple of (int, int)
        ``(shift_t, shift_r)``; also applied to the state (aligned
        pulses, time axis) and written to ``alignment_form_data`` with
        the bounds, the seed and the front index.
    """
    from dynamat.ontology.query import extract_numeric_value

    form = state.alignment_form_data if state.alignment_form_data is not None else {}
    state.alignment_form_data = form
    weights = {
        'fbc': float(form_number(form, "hasFBCWeight", 0.35)),
        'ccc': float(form_number(form, "hasCCCWeight", 0.25)),
        'srcv': float(form_number(form, "hasSRCVWeight", 0.25)),
        'nrmse': float(form_number(form, "hasNRMSEWeight", 0.15)),
        'ramp': float(form_number(form, "hasRampMatchWeight", 0.0) or 0.0),
        'linearity': float(form_number(form, "hasInitialLinearityWeight", 0.0) or 0.0),
    }
    front_thresh = form_number(form, "hasFrontThreshold")
    wave_speed = extract_numeric_value(
        (state.equipment_properties or {}).get('incident_bar', {}).get('wave_speed')) or 1.0
    aligner = PulseAligner(
        bar_wave_speed=float(wave_speed), specimen_height=1.0,
        k_linear=float(form_number(form, "hasKLinear", 0.35)), weights=weights,
        **({} if front_thresh is None else {'front_threshold': float(front_thresh)}),
    )
    inc = state.segmented_pulses['incident']
    trs = state.segmented_pulses['transmitted']
    dt_ms = resolve_dt_ms(state) if dt_ms is None else dt_ms
    time = np.arange(len(inc)) * dt_ms
    if state.is_elastic:
        a_inc, a_trs, shift_t = aligner.align_elastic(
            inc, trs, time, search_bounds_t=tuple(bounds_t), seed=seed)
        shift_r, a_ref = 0, None
    else:
        a_inc, a_trs, a_ref, shift_t, shift_r = aligner.align(
            inc, trs, state.segmented_pulses['reflected'], time,
            search_bounds_t=tuple(bounds_t), search_bounds_r=tuple(bounds_r), seed=seed)
    front_idx = _finish_alignment(state, a_inc, a_trs, a_ref, dt_ms)
    form.update({
        f"{DYN_NS}hasTransmittedSearchMin": int(bounds_t[0]),
        f"{DYN_NS}hasTransmittedSearchMax": int(bounds_t[1]),
        f"{DYN_NS}hasReflectedSearchMin": int(bounds_r[0]),
        f"{DYN_NS}hasReflectedSearchMax": int(bounds_r[1]),
        f"{DYN_NS}hasTransmittedShiftValue": int(shift_t),
        f"{DYN_NS}hasReflectedShiftValue": int(shift_r),
        f"{DYN_NS}hasAlignmentSeed": int(seed),
        f"{DYN_NS}hasFrontIndex": front_idx,
    })
    return int(shift_t), int(shift_r)


def calculate(state: AnalysisState, ontology_manager: OntologyManager) -> dict[str, Any]:
    """Run the stress/strain calculation, as the results page does.

    The calculator returns SI; each array is converted back to its
    series-metadata display unit under the semantic ``*_windowed``
    names (``state.calculation_results``, what ``processed/`` holds and
    :mod:`~dynamat.mechanical.shpb.reprocess` reads), and the same
    names keep the SI arrays (``state.calculation_results_si``, the
    metrics bridge's input).

    Returns
    -------
    dict of str to Any
        ``state.calculation_results``.
    """
    from .io.series_config import get_series_metadata, get_windowed_series_metadata

    calculator, incident, transmitted, reflected, time_si, converter = build_calculator(
        equipment=state.equipment_properties,
        specimen_data=state.specimen_data,
        aligned_pulses=state.aligned_pulses,
        time_vector=state.time_vector,
        ontology_manager=ontology_manager,
        is_elastic=state.is_elastic,
    )
    results_si = calculator.calculate(incident, transmitted, reflected, time_si)

    series_meta = get_series_metadata(ontology_manager)
    windowed_meta = get_windowed_series_metadata(ontology_manager)
    rename = dict(WINDOWED_RENAME)
    if state.is_elastic:
        rename.pop('reflected', None)

    results: dict[str, Any] = {}
    results_si_named: dict[str, Any] = {}
    for key, arr in results_si.items():
        out_key = rename.get(key, key)
        results_si_named[out_key] = arr
        meta = series_meta.get(key) or windowed_meta.get(out_key)
        if meta and meta.get('unit') and hasattr(arr, '__len__'):
            results[out_key] = converter.array_from_si(arr, meta['unit'])
        else:
            results[out_key] = arr
    state.calculation_results = results
    state.calculation_results_si = results_si_named
    return results


def evaluate_metrics(state: AnalysisState, ontology_manager: OntologyManager) -> Any:
    """Evaluate the trust card of a specimen test, as the results page does.

    Writes ``state.metrics_result`` and ``state.metrics_form_data`` (the
    ``dyn:ScienceTrustCard`` form data, computed on ``dyn:<test_id>``).

    Raises
    ------
    NotImplementedError
        An elastic test (its reduced card is not wired headless yet).
    """
    if state.is_elastic:
        raise NotImplementedError("elastic (bar-on-bar) trust cards are not evaluated headless")
    from .metrics import evaluate_all
    from .metrics.bridge import extract_metrics_inputs, metrics_result_to_form_data

    metrics_result = evaluate_all(**extract_metrics_inputs(state, ontology_manager))
    state.metrics_result = metrics_result
    clean_id = state.specimen_id.replace('-', '_') if state.specimen_id else None
    test_uri = f"dyn:{clean_id}_SHPBTest" if clean_id else "dyn:_val_equipment"
    state.metrics_form_data = metrics_result_to_form_data(metrics_result, test_uri, ontology_manager)
    return metrics_result
