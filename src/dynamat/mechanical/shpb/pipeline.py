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
   ``dyn:PulseDetectionParams`` form data (:func:`derived_pulse_points`,
   shared by the wizard and the headless service, fills the striker's
   pulse points where the operator chose none): the computed windows
   (``state.computed_windows``); the operator's windows
   (``state.user_windows``, hand-set ones pass :func:`check_windows`)
   stay in effect over them, :func:`settle_windows` sets the windows the
   analysis uses (:func:`effective_windows`);
2. :func:`segment_pulses` -- :meth:`PulseDetector.segment` with the
   ``dyn:SegmentationParams`` form data, keeping each segment's raw
   offset;
3. :func:`apply_stored_shifts` or :func:`align_shifts` -- the stored
   shift pair, or the seeded search (:func:`search_shifts`: the two-pass
   seeded ensemble, or one seeded search replaying a stored one;
   :func:`search_mode` is the rule, shared by the wizard and the headless
   service, that picks between the two).  The shifts, the front index and
   the search's evidence land on ``state.shift_search``
   (:class:`~dynamat.mechanical.shpb.io.shift_search.ShiftSearch`), the
   inputs stay on ``state.alignment_form_data``;
4. :func:`calculate` -- :func:`build_calculator` and the calculator,
   results in display units and in SI, as the results page keeps them;
5. :func:`evaluate_metrics` -- the DQV trust card (the full card of a
   specimen test, the reduced card of an elastic bar-on-bar test); the
   wizard's results page calls it too.

**The response end** (2026-12-10): the operator's
``dyn:hasResponseEndIndex`` on the alignment form data, an exclusive index
on the incident segment (:mod:`~dynamat.mechanical.shpb.io.response_end`).
The calculation runs on the whole segment (``processed/`` keeps it); what
reads the response reads it up to the end: :func:`response_end`, checked
by :func:`response_end_problem`, and :func:`response_results`, the cut
view of the results; the trust card (:func:`evaluate_metrics`, through
the bridge).  An alignment in another segment length than the one the end
was set in clears it (:func:`_finish_alignment`).

Inputs: :func:`load_raw_csv` reads a raw CSV as the raw-data page
does (column map, units converted to the raw series units, sampling
interval off the whole time column), :func:`load_specimen_data` the
specimen's flat property dict.  Search regions:
:func:`toe_search_bounds` is the box around the v2 rules' shift pair
(the first automatic region), :func:`expected_shifts` the shift pair the
bars and gauges predict (the last); :func:`shift_source` the one-word
``"User"`` / ``"Computed"`` rule for a pair (each shift carries its own
on the record).

**Operator values** (2026-10-19): an operator-set value outweighs a
computed one.  The record keeps the method's value of each pulse's
window, the detection and segmentation settings, the t = 0 threshold and
the shifts, and the operator's beside it when it differs
(:mod:`~dynamat.mechanical.shpb.io.operator_values`).  The form data
holds the value in effect; :func:`computed_settings` is the method's
value of the settings, today's rule on both routes (the striker's
2L/C, the ontology defaults), and ``state.operator_settings`` names the
settings an operator set (the computed value is recomputed for the
others).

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
  ``dyn:hasPulseWindow`` (``dyn:PulseWindow``: ``dyn:hasStartIndex`` /
  ``dyn:hasEndIndex``, computed and the operator's)
- the numeric settings above and below, ``dyn:hasKTrials`` and
  ``dyn:hasFrontThreshold`` -- operator value pairs
  (:func:`computed_settings`)
- ``dyn:SegmentationParams`` -- ``dyn:hasSegmentPoints`` /
  ``dyn:hasSegmentThreshold`` / ``dyn:hasSegmentSignTolerance``
- ``dyn:AlignmentParams`` -- the search inputs: the requested box
  (``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` corridors,
  bounds dicts in the form data, with ``dyn:hasShiftSearchRegion``),
  ``dyn:hasKLinear``, ``dyn:hasFrontThreshold``, the weights
  (:data:`WEIGHT_PROPERTIES`: ``dyn:hasFBCWeight`` ... ``dyn:hasToeWeight``
  / ``dyn:hasTimingWeight``, read by :func:`alignment_weights`); those
  inputs (:func:`search_inputs`) and the search's first seed decide
  replay vs search (:func:`search_mode`)
- ``dyn:ShiftSearchActivity`` / ``dyn:hasTransmittedShift`` /
  ``dyn:hasReflectedShift`` / ``dyn:hasFrontIndex`` on the test -- the
  search and its results, kept as ``state.shift_search`` (written and
  read by :mod:`dynamat.mechanical.shpb.io.shift_search`)
- ``dyn:hasGaugeFactor`` / ``dyn:hasGaugeResistance`` /
  ``dyn:hasCalibrationVoltage`` / ``dyn:hasCalibrationResistance`` -- the
  gauges' volts-to-strain factors (:func:`strain_factors`)
- ``dyn:hasSamplingInterval`` -- the time base (us on the state)
- ``dc:source`` on each result shift -- ``"User"`` / ``"Computed"``
  (:func:`shift_source` words the pair)
- ``dyn:hasDistanceFromSpecimen`` / ``dyn:hasWaveSpeed`` -- the geometry
  of :func:`expected_shifts`
- ``dyn:hasSeriesUnit`` -- the raw series units :func:`load_raw_csv`
  converts to
- ``dyn:hasResponseEndIndex`` / ``dyn:hasCenteredSegmentPoints`` -- the
  operator's end of the response and the segment length it was set in
  (:func:`response_end`, :func:`_finish_alignment`)
- ``dyn:hasRawSeries`` / ``dyn:hasOptionalRawSeries`` -- the required
  (:data:`RAW_CHANNELS`) and optional (:data:`OPTIONAL_RAW_CHANNELS`,
  ``dyn:LaserGateSignal``) raw channels :func:`load_raw_csv` maps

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
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from .core import PulseAligner, PulseDetector
from .core.pulse_alignment import EnsembleAlignment
from .io import build_calculator
from .io import response_end as RE
from .io import shift_search as SS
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
#: The segment length the ontology defaults to (``dyn:hasSegmentPoints``); the
#: fallback of :func:`computed_settings` when no ontology is at hand.
_DEFAULT_SEGMENT_POINTS = 25000
_DEFAULT_K_TRIALS = "6000,4000,2000"
#: The other numeric detection and segmentation defaults, same use (local names).
_DEFAULT_DETECTION: dict[str, Any] = {
    "hasPulsePoints": _DEFAULT_PULSE_POINTS, "hasKTrials": _DEFAULT_K_TRIALS,
    "hasMinSeparation": 12000, "hasDetectionLowerBound": 10000, "hasDetectionUpperBound": 115000,
}
_DEFAULT_SEGMENTATION: dict[str, Any] = {
    "hasSegmentPoints": _DEFAULT_SEGMENT_POINTS, "hasSegmentThreshold": 0.01, "hasSegmentSignTolerance": 0.0,
}
_DEFAULT_K_LINEAR = 0.35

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
    loaded_alignment_form_data: dict[str, Any] | None = None   # the loaded record's, as stored
    loaded_shift_search: Any | None = None   # the loaded record's ShiftSearch (io.shift_search)
    operator_settings: dict[str, Any] = field(default_factory=dict)
    """The settings an operator set (:func:`~.io.operator_values.slot` keys -> value): kept over the computed ones."""

    # -- computed ---------------------------------------------------------
    raw_dt_ms: float | None = None
    """Sample spacing measured off the raw time column, in milliseconds."""
    equipment_properties: dict[str, Any] | None = None
    pulse_characteristics: dict[str, Any] | None = None
    pulse_windows: dict[str, tuple] = field(default_factory=dict)
    """The windows the analysis uses (:func:`settle_windows`: the operator's, else the computed ones)."""
    computed_windows: dict[str, tuple] = field(default_factory=dict)
    """The detector's windows (the method's; a loaded record: the stored computed ones)."""
    user_windows: dict[str, tuple] = field(default_factory=dict)
    """The operator's windows, kept over the computed ones."""
    segmented_pulses: dict[str, np.ndarray] = field(default_factory=dict)
    centering_shifts: dict[str, int] = field(default_factory=dict)
    segment_raw_starts: dict[str, int] = field(default_factory=dict)
    aligned_pulses: dict[str, np.ndarray | None] = field(default_factory=dict)
    time_vector: np.ndarray | None = None
    shift_search: Any | None = None
    """The applied shifts, front index and search evidence (:class:`~.io.shift_search.ShiftSearch`)."""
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

    1. The canonical name itself (``time`` / ``incident`` / ``transmitted``,
       and the optional ``laser``).  The export renames the mapped columns
       of the imported frame to these before writing ``raw/``, and
       ``CSVDataHandler.validate_structure`` requires the three, so every
       stored raw CSV uses them.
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
        Canonical channel name — ``'time'``, ``'incident'``, ``'transmitted'``
        or the optional ``'laser'``.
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
    seg = getattr(state, "segmentation_form_data", None) or {}
    stored = form_number(seg, "hasSegmentPoints")
    if stored is None:
        stored = form_number(getattr(state, "alignment_form_data", None) or {}, "hasCenteredSegmentPoints")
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
    return int(round(float(stored)))


def effective_windows(state: AnalysisState, pulses=SPECIMEN_PULSES) -> dict[str, tuple[int, int]]:
    """The window each pulse uses: the operator's (``state.user_windows``), else the computed one.

    On a record the :class:`~dynamat.mechanical.shpb.io.TestTTLLoader`
    loaded, the windows it applied (the stored operator / computed pair,
    :func:`~dynamat.mechanical.shpb.io.operator_values.read_window`).
    """
    out: dict[str, tuple[int, int]] = {}
    for pulse in pulses:
        window = state.user_windows.get(pulse) or state.computed_windows.get(pulse)
        if window is not None:
            out[pulse] = (int(window[0]), int(window[1]))
    return out


def settle_windows(state: AnalysisState, pulses=SPECIMEN_PULSES) -> dict[str, tuple[int, int]]:
    """Set ``state.pulse_windows`` to the :func:`effective_windows` and return them.

    An operator window equal to the computed one is dropped
    (:func:`~dynamat.mechanical.shpb.io.operator_values.operator_value`):
    the computed window alone is then in effect, and stored.
    """
    from .io.operator_values import operator_value

    state.user_windows = {
        pulse: tuple(int(v) for v in window) for pulse, window in state.user_windows.items()
        if operator_value(window, state.computed_windows.get(pulse)) is not None
    }
    state.pulse_windows = effective_windows(state, pulses)
    return dict(state.pulse_windows)


def computed_settings(
    state: AnalysisState, ontology_manager: OntologyManager | None = None, pulses=SPECIMEN_PULSES,
) -> dict[str, Any]:
    """The method's value of each operator-overridable setting, as both routes compute it today.

    ``dyn:hasPulsePoints`` per pulse: the striker's 2L/C at the sampling
    interval (``state.pulse_characteristics['pulse_points']``), else the
    ontology default; the other detection settings
    (:data:`~dynamat.mechanical.shpb.io.operator_values.PULSE_SETTINGS`)
    per pulse: the ontology default with the pulse's per-link override
    (user decision 2026-10-19: the headless service's
    session lending is an operator value);
    ``dyn:hasFrontThreshold`` and the segmentation settings: the ontology
    defaults
    (``gui:hasDefaultValue``), the values the wizard's forms open on and
    the headless service starts from.  No new decision rule is wired
    here (``decision_rules.pick_front_threshold`` /
    ``choose_segment_points`` stay unwired).

    Parameters
    ----------
    state : AnalysisState
        Needs ``pulse_characteristics`` for the pulse points.
    ontology_manager : OntologyManager or None, optional
        For the defaults; ``None`` uses the pipeline's fallbacks (the
        same values).
    pulses : iterable of str, optional
        The test's pulses.

    Returns
    -------
    dict
        :func:`~dynamat.mechanical.shpb.io.operator_values.slot` keys
        (``"incident|<hasPulsePoints>"``, ``"incident|<hasKTrials>"`` ..., the threshold and
        segmentation property URIs) -> the computed value.
    """
    from .core.pulse_alignment import DEFAULT_FRONT_THRESHOLD
    from .io import operator_values as OV
    from .io.record_writer import DETECTION_LINKS

    def defaults(class_name: str, link: str | None = None) -> dict[str, Any]:
        if ontology_manager is None:
            return {}
        from dynamat.ontology.query.form_defaults import sub_record_defaults

        return sub_record_defaults(ontology_manager, f"{DYN_NS}{class_name}", link)

    def pick(values: dict[str, Any], prop: str, fallback: Any) -> Any:
        value = OV.setting_from_form(values.get(prop))
        return OV.normalise(prop, fallback if value is None else value)

    points = (getattr(state, "pulse_characteristics", None) or {}).get("pulse_points")
    out: dict[str, Any] = {}
    for pulse in pulses:
        values = defaults("PulseDetectionParams", DETECTION_LINKS[pulse])
        for prop in OV.PULSE_SETTINGS:
            out[OV.slot(prop, pulse)] = pick(values, prop, _DEFAULT_DETECTION[local_name(prop)])
        if points:
            out[OV.slot(OV.PULSE_POINTS, pulse)] = int(points)
    out[OV.FRONT_THRESHOLD] = pick(defaults("AlignmentParams"), OV.FRONT_THRESHOLD, DEFAULT_FRONT_THRESHOLD)
    values = defaults("SegmentationParams")
    for prop in OV.SEGMENTATION_SETTINGS:
        out[prop] = pick(values, prop, _DEFAULT_SEGMENTATION[local_name(prop)])
    return out


def effective_pulse_points(state: Any, pulse: str = "incident") -> int | None:
    """The pulse points in effect for *pulse*: the operator's value when set, else the computed 2L/C.

    The count the detection ran with (``state.detection_form_data[pulse]``
    holds the operator's count where one is set and the computed one
    otherwise, on the wizard, the headless service and a loaded record),
    falling back to the striker's 2L/C (``state.pulse_characteristics``)
    when the detection data carries none.  The metrics bridge ends the
    trust card's pulse at the front index plus the incident's (user
    decision 2026-10-19: the metrics follow the value in effect).

    Parameters
    ----------
    state : object
        An analysis state (headless or the wizard's).
    pulse : str, optional
        The pulse.

    Returns
    -------
    int or None
    """
    detection = (getattr(state, "detection_form_data", None) or {}).get(pulse) or {}
    points = form_number(detection, "hasPulsePoints")
    if points is None:
        points = (getattr(state, "pulse_characteristics", None) or {}).get("pulse_points")
    return None if points is None else int(round(float(points)))


def note_operator_setting(
    state: AnalysisState, prop: str, value: Any, computed: dict[str, Any], pulse: str | None = None,
) -> Any | None:
    """Record whether a setting's form *value* is the operator's (``state.operator_settings``).

    The value is the operator's when it differs from the computed one
    (*computed*, :func:`computed_settings`); equal (the method's value
    accepted, or typed back) it is not, and a previous operator value
    for the slot is dropped.  The wizard's pages call it when they save
    their forms, so a later visit keeps the operator's value and
    recomputes a computed one.

    Parameters
    ----------
    state : AnalysisState
        Holds ``operator_settings``.
    prop : str
        One of :data:`~dynamat.mechanical.shpb.io.operator_values.SETTINGS`.
    value : Any
        The form's value (a number or a QV dict; ``None``: not set).
    computed : dict
        :func:`computed_settings`.
    pulse : str or None, optional
        The pulse of a per-pulse setting (:data:`~dynamat.mechanical.shpb.io.operator_values.PULSE_SETTINGS`).

    Returns
    -------
    Any or None
        The operator's value, or ``None`` when the computed one is in effect.
    """
    from .io import operator_values as OV

    key = OV.slot(prop, pulse)
    user = OV.operator_value(OV.setting_from_form(value), computed.get(key))
    settings = dict(getattr(state, "operator_settings", None) or {})
    if user is None:
        settings.pop(key, None)
    else:
        settings[key] = OV.normalise(prop, user)
    state.operator_settings = settings
    return settings.get(key)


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
# Inputs: the specimen and a raw CSV
# ----------------------------------------------------------------------

#: Raw channels a specimen test maps (the ontology's raw series of
#: ``dyn:SHPBCompression``, by their default column names).
RAW_CHANNELS: tuple[str, ...] = ('time', 'incident', 'transmitted')

#: Raw channels a test may carry but does not need (the ontology's
#: ``dyn:hasOptionalRawSeries`` of ``dyn:SHPBCompression``): mapped when
#: named or found by canonical name, skipped otherwise.
OPTIONAL_RAW_CHANNELS: tuple[str, ...] = ('laser',)


def load_specimen_data(specimen_uri: str, ontology_manager: OntologyManager) -> dict[str, Any] | None:
    """Specimen properties, flat-keyed by full ``dyn:`` URI.

    :func:`build_calculator` reads ``dyn:hasOriginalCrossSection`` /
    ``dyn:hasOriginalHeight`` / ``dyn:hasMaterial`` off this dict, so it needs
    the flat shape from :meth:`InstanceQueryBuilder.load_full_instance_data`,
    the same source the specimen-selection page uses.  ``SpecimenLoader``'s
    ``get_specimen_data`` returns a *bucketed* dict
    (``dimensions`` / ``material`` / ...) and is not interchangeable here.
    Used by :mod:`~dynamat.mechanical.shpb.regenerate` and the headless
    SHPB service.
    """
    from dynamat.config import config

    builder = ontology_manager.get_instance_index(
        config.specimen_roots(), f"{DYN_NS}Specimen", "*_specimen.ttl",
    )
    if builder is None:
        logger.error("No specimen instance index available")
        return None
    data = builder.load_full_instance_data(specimen_uri)
    if not data:
        return None
    data = dict(data)
    data.setdefault("uri", specimen_uri)
    return data


def load_raw_csv(
    state: AnalysisState,
    csv_path: Path | str,
    ontology_manager: OntologyManager,
    *,
    column_mapping: dict[str, str] | None = None,
    unit_mapping: dict[str, str] | None = None,
) -> None:
    """Read a raw SHPB CSV into *state*, as the wizard's raw-data page does.

    Each mapped column is converted from the unit it was recorded in to
    its raw series' unit (``dyn:hasSeriesUnit`` of the class's raw
    series: ms for time, V for the gauges) and rounded to the decimals
    the stored raw CSV keeps
    (:func:`~dynamat.mechanical.shpb.io.csv_data_handler.round_raw_signals`),
    and the sampling interval is measured off the whole time column and rounded the way the page
    rounds it (:func:`~dynamat.mechanical.shpb.io.sampling.round_significant`).

    Parameters
    ----------
    state : AnalysisState
        Receives ``raw_df``, ``csv_file_path``, ``column_mapping``,
        ``unit_mapping``, ``total_samples``, ``sampling_interval`` (us),
        ``raw_dt_ms`` and ``raw_file_metadata``.
    csv_path : path-like
        The CSV.
    ontology_manager : OntologyManager
        Raw series units, unit conversion.
    column_mapping : dict or None, optional
        ``time`` / ``incident`` / ``transmitted`` (and the optional
        ``laser``, :data:`OPTIONAL_RAW_CHANNELS`) -> column name in the
        CSV; a channel left out is found by its canonical name (case
        ignored).  An optional channel neither named nor found is
        skipped.
    unit_mapping : dict or None, optional
        Channel -> unit the column was recorded in (URI or ``unit:``
        CURIE); a channel left out is taken to be in its series unit.

    Raises
    ------
    ValueError
        A required channel has no column, a named optional column is
        missing, or a unit does not convert.
    """
    from dynamat.ontology.core.namespace_manager import NamespaceManager
    from dynamat.ontology.qudt import QUDTConverter
    from .io.csv_data_handler import round_raw_signals
    from .io.sampling import round_significant

    path = Path(csv_path)
    frame = pd.read_csv(path)
    given = column_mapping or {}
    columns: dict[str, str] = {}
    for channel in RAW_CHANNELS:
        name = given.get(channel)
        column = name if name in frame.columns else resolve_raw_column(frame, channel, {})
        if column is None:
            raise ValueError(f"no {channel!r} column in {path.name} "
                             f"(columns: {list(frame.columns)})")
        columns[channel] = column
    for channel in OPTIONAL_RAW_CHANNELS:
        name = given.get(channel)
        column = name if name in frame.columns else resolve_raw_column(frame, channel, {})
        if column is None:
            if name:
                raise ValueError(f"no {name!r} column for {channel!r} in {path.name} "
                                 f"(columns: {list(frame.columns)})")
            continue
        columns[channel] = column

    queries = ontology_manager.domain_queries
    series_units = {
        s.get('default_column_name'): s.get('unit')
        for s in (*queries.get_raw_series_for_class(f"{DYN_NS}SHPBCompression"),
                  *queries.get_optional_raw_series_for_class(f"{DYN_NS}SHPBCompression"))
    }
    converter = QUDTConverter(ontology_manager.qudt_manager)
    units: dict[str, dict[str, str]] = {}
    for channel, column in columns.items():
        target = series_units.get(channel) or ''
        source = NamespaceManager.normalize_qudt_uri((unit_mapping or {}).get(channel) or '') or target
        if source and target and source != target:
            try:
                frame[column] = converter.convert_array(frame[column].to_numpy(dtype=float), source, target)
            except Exception as exc:  # any converter failure: the unit is unusable
                raise ValueError(f"{channel}: {source} does not convert to {target}: {exc}") from exc
        units[channel] = {'unit': target}

    frame = round_raw_signals(frame)
    state.raw_df = frame
    state.csv_file_path = path
    state.column_mapping = columns
    state.unit_mapping = units
    state.total_samples = len(frame)
    dt_ms = measure_sampling_interval(frame[columns['time']].to_numpy(dtype=float))
    state.raw_dt_ms = dt_ms
    state.sampling_interval = round_significant(dt_ms * 1e3) if dt_ms else None
    state.raw_file_metadata = {
        f"{DYN_NS}hasFilePath": str(path),
        f"{DYN_NS}hasFileFormat": path.suffix.lstrip('.'),
        f"{DYN_NS}hasFileSize": path.stat().st_size,
        f"{DYN_NS}hasDataPointCount": len(frame),
        f"{DYN_NS}hasColumnCount": len(frame.columns),
    }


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


def derived_pulse_points(chars: dict[str, Any] | None, chosen) -> int | None:
    """The striker's pulse points for one pulse's detection, or ``None`` where one was chosen.

    The rule the wizard's detection page and the headless service share:
    ``pulse_characteristics['pulse_points']`` (``2L/C`` of the striker
    at the sampling interval, the computed value) fills
    ``dyn:hasPulsePoints`` only where the operator chose none (a stored
    operator value, or the caller / the typed form), so an edit of an
    analysed record re-detects with its operator's pulse points and
    recomputes computed ones.

    Parameters
    ----------
    chars : dict or None
        The pulse characteristics
        (:func:`~dynamat.mechanical.shpb.io.record_setup.compute_pulse_characteristics`).
    chosen : collection of str
        The detection properties (full URIs) the operator chose for this
        pulse.

    Returns
    -------
    int or None
        The pulse points to apply; ``None`` when ``dyn:hasPulsePoints``
        is chosen or nothing was derived.
    """
    if f"{DYN_NS}hasPulsePoints" in chosen:
        return None
    points = (chars or {}).get("pulse_points")
    return int(points) if points else None


def check_windows(
    windows: dict[str, tuple[int, int]], pulses, n_samples: int,
) -> dict[str, tuple[int, int]]:
    """Validate hand-set windows: one per pulse, each inside the raw signal.

    The rule the headless service applies to ``windows=`` (and to a
    stored record's operator windows) and the wizard's detection page to
    a loaded record's operator windows (``state.user_windows``).

    Parameters
    ----------
    windows : mapping of str to (int, int)
        ``(start, end)`` sample indices per pulse.
    pulses : iterable of str
        The pulses the test has; *windows* must name exactly these.
    n_samples : int
        Length of the raw signal.

    Returns
    -------
    dict of str to (int, int)
        The windows as ``int`` pairs, in *pulses* order.

    Raises
    ------
    ValueError
        A pulse is missing or extra, or a window is not
        ``0 <= start < end <= n_samples``.
    """
    pulses = list(pulses)
    missing = set(pulses) - set(windows)
    if missing:
        raise ValueError(f"windows= needs every pulse ({', '.join(pulses)}); missing {sorted(missing)}")
    extra = set(windows) - set(pulses)
    if extra:
        raise ValueError(f"windows= for pulses this test does not have: {sorted(extra)}")
    found: dict[str, tuple[int, int]] = {}
    for pulse in pulses:
        start, end = (int(v) for v in windows[pulse])
        if not 0 <= start < end <= n_samples:
            raise ValueError(f"{pulse} window ({start}, {end}) is outside 0..{n_samples}")
        found[pulse] = (start, end)
    return found


def detect_windows(
    state: AnalysisState, pulses, *, missing_ok: bool = False,
) -> dict[str, tuple[int, int]]:
    """Run :class:`PulseDetector` per pulse with its detection form data: the computed windows.

    Parameters
    ----------
    state : AnalysisState
        Needs ``raw_df`` and ``detection_form_data[pulse]``.
    pulses : iterable of str
        Pulse names (``incident`` / ``transmitted`` / ``reflected``).
    missing_ok : bool, optional
        A pulse the detector finds nothing for is left out instead of
        raising (a caller with the operator's window for it).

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
        :meth:`PulseDetector.find_window` found nothing (unless
        *missing_ok*).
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
        try:
            window = detector.find_window(
                _signal(state, pulse),
                lower_bound=as_int(form_number(det, "hasDetectionLowerBound")),
                upper_bound=as_int(form_number(det, "hasDetectionUpperBound")),
                metric=metric_of(det.get(f"{DYN_NS}hasSelectionMetric")),
            )
        except RuntimeError as exc:
            if not missing_ok:
                raise
            logger.info("No %s window detected (%s); the operator's is used", pulse, exc)
            continue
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
    """Store the aligned pulses and the t = 0 time axis; return the front index.

    Every alignment ends here (a search, a replay, stored or operator
    shifts applied), so here the alignment form data's segment-length copy
    (``dyn:hasCenteredSegmentPoints``) is set to the length aligned, and an
    operator's response end set in another length is cleared: its index
    would point at another sample of the new segment (a warning is logged;
    the caller compares :func:`response_end` before and after to tell the
    operator).  An end is kept when the windows or shifts change: it moves
    with them, an index on the segment.
    """
    state.aligned_pulses = {'incident': inc, 'transmitted': trs}
    if not state.is_elastic:
        state.aligned_pulses['reflected'] = ref
    if state.alignment_form_data is not None:
        form = dict(state.alignment_form_data)   # a new dict: the caller's stays as given
        frame = form_number(form, "hasCenteredSegmentPoints")
        end = RE.response_end_of(form)
        if end is not None and frame is not None and int(round(float(frame))) != len(inc):
            logger.warning("Response end %d was set in a %d-point segment; the alignment is on %d "
                           "points: the end is cleared", end, int(round(float(frame))), len(inc))
            form.pop(RE.RESPONSE_END, None)
            form.pop("hasResponseEndIndex", None)
        form[RE.SEGMENT_POINTS_COPY] = int(len(inc))
        state.alignment_form_data = form
    align_form = state.alignment_form_data or {}
    front_thresh = form_number(align_form, "hasFrontThreshold")
    kwargs = {} if front_thresh is None else {'front_thresh': float(front_thresh)}
    time_aligned, front_idx = PulseAligner.compute_aligned_time(inc, dt_ms, **kwargs)
    state.time_vector = time_aligned
    return int(front_idx)


def apply_stored_shifts(state: AnalysisState, dt_ms: float | None = None) -> int:
    """Apply the **stored** shifts and rebuild the aligned time axis.

    :meth:`PulseAligner.align` is never called here: a stored analysis
    replays exactly (see :func:`search_shifts` for a new one).  The
    applied pair is :attr:`~dynamat.mechanical.shpb.io.shift_search.ShiftSearch.applied`:
    the operator's shift where one is set over the computed one.

    Parameters
    ----------
    state : AnalysisState
        Needs the segments and the stored shifts on ``state.shift_search``
        (the record's ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``,
        or a legacy record's ``dyn:hasTransmittedShiftValue`` /
        ``dyn:hasReflectedShiftValue``, as the loader reads them).
    dt_ms : float or None, optional
        Time step in ms; ``None`` resolves it with :func:`resolve_dt_ms`.

    Returns
    -------
    int
        The front index (t = 0 sample of the aligned time axis), also set
        on ``state.shift_search``.

    Raises
    ------
    ValueError
        No stored shifts, or no usable time base.
    """
    search = state.shift_search
    if search is None:
        raise ValueError(
            "no stored shifts (dyn:hasTransmittedShift) — refusing to re-run the "
            "stochastic alignment search"
        )
    inc, trs, ref = PulseAligner.apply_shifts(
        state.segmented_pulses['incident'], state.segmented_pulses['transmitted'],
        state.segmented_pulses.get('reflected'), shift_t=search.applied[0], shift_r=search.applied[1],
    )
    front = _finish_alignment(state, inc, trs, ref, resolve_dt_ms(state) if dt_ms is None else dt_ms)
    state.shift_search = SS.with_front_index(search, front)
    return front


#: Fitness weight key (:data:`~dynamat.mechanical.shpb.core.pulse_alignment.WEIGHT_KEYS`)
#: -> its ``dyn:AlignmentParams`` property.
WEIGHT_PROPERTIES: dict[str, str] = {
    'fbc': 'hasFBCWeight', 'ccc': 'hasCCCWeight', 'srcv': 'hasSRCVWeight', 'nrmse': 'hasNRMSEWeight',
    'ramp': 'hasRampMatchWeight', 'linearity': 'hasInitialLinearityWeight',
    'toe': 'hasToeWeight', 'timing': 'hasTimingWeight',
}


def alignment_weights(form: dict[str, Any] | None) -> dict[str, float]:
    """The fitness weights an ``dyn:AlignmentParams`` form-data dict records.

    A weight the form does not carry takes its value in the fitness
    before 2026-10-15
    (:data:`~dynamat.mechanical.shpb.core.pulse_alignment.LEGACY_WEIGHTS`:
    FBC 0.35, CCC 0.25, SRCV 0.25, NRMSE 0.15, every other term 0), so a
    record aligned before ``dyn:hasToeWeight`` / ``dyn:hasTimingWeight``
    existed scores as it was aligned.  A new analysis's form carries all
    eight (the ontology defaults).  The wizard's alignment page, the
    headless search and the acceptance checks all read the weights here.

    Parameters
    ----------
    form : dict or None
        Property-URI keyed alignment form data (QV dicts unwrapped).

    Returns
    -------
    dict of str to float
        Keyed as :data:`WEIGHT_PROPERTIES`.
    """
    from .core.pulse_alignment import LEGACY_WEIGHTS

    out = {}
    for key, prop in WEIGHT_PROPERTIES.items():
        value = form_number(form or {}, prop)
        out[key] = float(LEGACY_WEIGHTS.get(key, 0.0) if value is None else value)
    return out


def absent_weights(form: dict[str, Any] | None) -> dict[str, float]:
    """The fitness weights *form* does not carry, at the value :func:`alignment_weights` reads for them.

    Property-URI keyed, so a caller can lay them under the form data and
    carry every weight explicitly: the headless service writes them out
    on a re-analysed record, the wizard's alignment page shows them in
    its form for a loaded record (the record's fitness, not the current
    defaults).  Empty for a form that carries all eight.
    """
    from .core.pulse_alignment import LEGACY_WEIGHTS

    return {f"{DYN_NS}{prop}": float(LEGACY_WEIGHTS.get(key, 0.0))
            for key, prop in WEIGHT_PROPERTIES.items() if form_number(form or {}, prop) is None}


#: Decimals the alignment form's double spin boxes keep (the widget factory's
#: six): a weight or k-linear equal to that precision is an unchanged input.
_INPUT_DECIMALS = 6


def search_inputs(form: dict[str, Any] | None, *, is_elastic: bool) -> dict[str, Any]:
    """The seeded search's inputs a ``dyn:AlignmentParams`` form records, as :func:`search_shifts` reads them.

    The requested box (``'transmitted'``, and ``'reflected'`` on a
    specimen test: an elastic test searches T only; ``(lower, upper)``
    from the ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``
    bounds dict, :func:`~dynamat.mechanical.shpb.io.shift_search.box_of`),
    k-linear, the eight weights (:func:`alignment_weights`: an absent one
    is its legacy value), and the t = 0 threshold only while the
    ``'linearity'`` term is weighted (the one term it moves; at the
    default weight 0 it is not a search input).  An absent box is
    ``None``; weights and k-linear are rounded to the form's precision.
    The search's seed is not on the form (it is pass 1's first seed on
    the record): :func:`search_mode` compares it separately.
    """
    from .core.pulse_alignment import DEFAULT_FRONT_THRESHOLD

    form = form or {}
    axes = ('transmitted',) if is_elastic else ('transmitted', 'reflected')
    out: dict[str, Any] = {axis: SS.box_of(form, axis) for axis in axes}
    out['hasKLinear'] = round(float(form_number(form, 'hasKLinear', _DEFAULT_K_LINEAR)), _INPUT_DECIMALS)
    weights = alignment_weights(form)
    out.update({WEIGHT_PROPERTIES[key]: round(value, _INPUT_DECIMALS) for key, value in weights.items()})
    if weights['linearity']:
        threshold = form_number(form, 'hasFrontThreshold')
        out['hasFrontThreshold'] = round(
            float(DEFAULT_FRONT_THRESHOLD if threshold is None else threshold), _INPUT_DECIMALS)
    return out


def search_mode(
    stored: dict[str, Any] | None, current: dict[str, Any], *, is_elastic: bool,
    stored_seed: int | None = None, seed: int | None = None,
) -> Literal['replay', 'search']:
    """Replay a stored seeded search, or search anew: the rule the wizard and the headless service share.

    ``'replay'`` when *stored* (an analysed record's alignment inputs)
    carries the whole requested box and *current* (the inputs the next
    run would use) changes none of its :func:`search_inputs`, nor the
    seed: one seeded search on the stored choice's box and seed
    (:func:`align_shifts`), which returns the stored shifts of a record
    the ensemble aligned (an operator's legacy record replays with the
    fitness it was aligned with).  ``'search'`` otherwise: no stored
    record, a record without a box (a realign dropped it), or an input
    changed (a bound, a weight, k-linear, the seed, the threshold under a
    weighted linearity term) -- the two-pass ensemble on the current
    inputs, as for a new analysis.  A record that stores no seed (aligned
    before seeds were stored) replays with the current one.  Which box a
    search uses, and whether it may widen, stays the caller's (the
    operator's or the caller's box, the record's, or an automatic
    region).

    Parameters
    ----------
    stored : dict or None
        The record's ``dyn:AlignmentParams`` form data as stored (the
        layer the record itself carries, no ontology defaults under it:
        a default box is not a stored one).  ``None``: no analysed record.
    current : dict
        The alignment form data the next run reads.
    is_elastic : bool
        A bar-on-bar test: only the transmitted box is searched.
    stored_seed : int or None, optional
        The stored search's first seed
        (:attr:`~dynamat.mechanical.shpb.io.shift_search.ShiftSearch.first_seed`;
        a legacy record's stored seed); ``None``: none stored.
    seed : int or None, optional
        The first seed the next run would use.

    Returns
    -------
    str
        ``'replay'`` (one seeded search) or ``'search'`` (the ensemble).
    """
    if not stored:
        return 'search'
    before = search_inputs(stored, is_elastic=is_elastic)
    if any(before[axis] is None for axis in (('transmitted',) if is_elastic else ('transmitted', 'reflected'))):
        return 'search'
    after = search_inputs(current, is_elastic=is_elastic)
    if stored_seed is not None and seed is not None and int(stored_seed) != int(seed):
        return 'search'
    return 'replay' if before == after else 'search'


def strain_factors(equipment: dict[str, Any] | None) -> tuple[float, float] | None:
    """Volts-to-strain factors ``(incident gauge, transmission gauge)``, or ``None``.

    :func:`~dynamat.mechanical.shpb.core.stress_strain.gauge_conversion_factor`
    of ``equipment_properties['incident_gauge']`` / ``['transmission_gauge']``
    (the calculator's gauge parameters): what the alignment's ``'toe'``
    and ``'timing'`` terms compare the pulses in.  ``None`` when a gauge
    lacks a parameter (the terms then compare volts).
    """
    from dynamat.ontology.query import extract_numeric_value
    from .core.stress_strain import gauge_conversion_factor
    from .io.calculator_builder import _gauge_params

    factors = []
    for name in ('incident_gauge', 'transmission_gauge'):
        params = _gauge_params((equipment or {}).get(name) or {})
        if params is None:
            return None
        numbers = {k: extract_numeric_value(v) for k, v in params.items()}
        if any(v is None for v in numbers.values()):
            return None
        try:
            factors.append(float(gauge_conversion_factor(numbers)))
        except ZeroDivisionError:
            return None
    return factors[0], factors[1]


def shift_source(bounds_t: tuple[int, int], bounds_r: tuple[int, int], is_elastic: bool) -> str:
    """``"User"`` when every shift's search bounds are pinned (min = max), else ``"Computed"``.

    Pinned bounds are how an operator sets a shift by hand on the
    wizard's alignment page (the search then has one candidate), and how
    the headless service records a shift pair it was given.  An elastic
    test has no reflected shift, so only the transmitted bounds count.
    One word for the pair, as the checks and the run dashboard report
    it; the record carries one per shift (``dc:source`` on each result,
    :func:`~dynamat.mechanical.shpb.io.shift_search.from_ensemble`).
    """
    from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE

    pinned_t = bounds_t[0] == bounds_t[1]
    pinned_r = is_elastic or bounds_r[0] == bounds_r[1]
    return USER_SOURCE if pinned_t and pinned_r else COMPUTED_SOURCE


def _bar_geometry(state: AnalysisState, ontology_manager: OntologyManager) -> tuple[float, ...] | None:
    """``(d_inc, d_trs, c_inc, c_trs)`` in SI from ``state.equipment_properties``, or ``None``."""
    from dynamat.ontology.query import extract_numeric_value

    eq = state.equipment_properties or {}
    to_si = ontology_manager.domain_queries.convert_property_to_si

    def si(value: Any, prop: str) -> float | None:
        number = extract_numeric_value(value)
        return to_si(float(number), prop) if number else None

    values = (
        si(eq.get('incident_gauge', {}).get('distance_from_specimen'), 'dyn:hasDistanceFromSpecimen'),
        si(eq.get('transmission_gauge', {}).get('distance_from_specimen'), 'dyn:hasDistanceFromSpecimen'),
        si(eq.get('incident_bar', {}).get('wave_speed'), 'dyn:hasWaveSpeed'),
        si(eq.get('transmission_bar', {}).get('wave_speed'), 'dyn:hasWaveSpeed'),
    )
    return None if None in values else values


def expected_shifts(state: AnalysisState, ontology_manager: OntologyManager) -> tuple[float, float] | None:
    """The shift pair the bar geometry predicts for the segmented pulses.

    :func:`~dynamat.mechanical.shpb.core.pulse_alignment.geometric_shifts`
    over ``state.segment_raw_starts``, the two gauges' distances from the
    specimen and the incident / transmission bars' catalog wave speeds
    (``state.equipment_properties``, converted to SI through
    ``dyn:hasUnit``), and the sampling interval: the centre of the
    automatic search region, and what the acceptance checks compare with.

    Returns
    -------
    tuple of (float, float) or None
        ``(shift_t, shift_r)`` in samples (``shift_r`` is ``0.0`` on an
        elastic test: no reflected pulse); ``None`` when a distance, a
        wave speed, a segment offset or the sampling interval is missing.
    """
    from .core.pulse_alignment import geometric_shifts

    geometry = _bar_geometry(state, ontology_manager)
    starts = state.segment_raw_starts
    pulses = ELASTIC_PULSES if state.is_elastic else SPECIMEN_PULSES
    if geometry is None or not state.sampling_interval or not all(p in starts for p in pulses):
        return None
    starts = {p: starts[p] for p in pulses}
    d_inc, d_trs, c_inc, c_trs = geometry
    return geometric_shifts(
        starts, incident_gauge_distance=d_inc, transmitted_gauge_distance=d_trs,
        incident_wave_speed=c_inc, transmitted_wave_speed=c_trs,
        sampling_interval=float(state.sampling_interval) * 1e-6,
    )


#: Half-width (samples) of the search box around the v2 rules' shift pair
#: (:func:`toe_search_bounds`).  The operators' own T scatter between repeat
#: analyses is 176 / 425 samples (session median / p90, 95 operator-revised
#: analyses); on those 95 the ensemble gave the same shifts from +/- 250, 500
#: and 1000 boxes (76 % within 200 samples, never widened, no ask, 2026-10-15).
TOE_SEARCH_HALF_WIDTH: int = 500


def toe_search_bounds(
    state: AnalysisState,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """The search box around the v2 rules' shift pair, the ``"toe"`` rung of the search region.

    The centre is :func:`~dynamat.mechanical.shpb.core.decision_rules.align_v2`
    on the segments in absolute strain (T's toe on the incident's, R by
    the equilibrium timing), the same estimate the fitness's ``'toe'``
    term scores against, so the box holds the fitness's optimum; an
    elastic test centres T on
    :func:`~dynamat.mechanical.shpb.core.decision_rules.t_estimate` and
    searches no R.  Half-width :data:`TOE_SEARCH_HALF_WIDTH`.

    Parameters
    ----------
    state : AnalysisState
        Needs the segments and the gauges' parameters
        (``equipment_properties``, :func:`strain_factors`).

    Returns
    -------
    tuple or None
        ``(bounds_t, bounds_r, centre)``; ``None`` without both gauge
        factors or when the estimators find no edge.
    """
    from .core import decision_rules as rules

    factors = strain_factors(state.equipment_properties)
    pulses = ELASTIC_PULSES if state.is_elastic else SPECIMEN_PULSES
    if factors is None or not all(p in state.segmented_pulses for p in pulses):
        return None
    inc, trs = state.segmented_pulses['incident'], state.segmented_pulses['transmitted']
    try:
        if state.is_elastic:
            I, T, _ = rules.to_positive_strain(inc, trs, np.zeros(len(inc)), *factors)
            centre = (int(rules.t_estimate(I, T)[0]), 0)
        else:
            strain = rules.to_positive_strain(inc, trs, state.segmented_pulses['reflected'], *factors)
            centre = tuple(int(v) for v in rules.align_v2(*strain).shifts)
    except (ValueError, IndexError) as exc:   # no edge to fit: the rung cannot centre a box
        logger.debug("No v2 estimate for the search box: %s", exc)
        return None
    half = TOE_SEARCH_HALF_WIDTH
    return (centre[0] - half, centre[0] + half), (centre[1] - half, centre[1] + half), centre


def automatic_search_box(
    state: AnalysisState, ontology_manager: OntologyManager,
) -> tuple[str, tuple[int, int], tuple[int, int], tuple[int, int] | None] | None:
    """The automatic search box of a new analysis: the rule the wizard and the headless service share.

    The box around the v2 rules' shift pair (:func:`toe_search_bounds`,
    region ``"toe"``), else around the pair the bar geometry predicts
    (:func:`expected_shifts` and
    :func:`~dynamat.mechanical.shpb.core.pulse_alignment.geometric_search_bounds`,
    region ``"geometric"``).  Either is searched with widening (the
    ensemble widens it once when pass 1's median sits on a bound); a box
    the operator or the caller gives instead is searched as given.
    The record stores the box as the requested one with its region
    (``dyn:ToeSearchRegion`` / ``dyn:GeometricSearchRegion``).

    Parameters
    ----------
    state : AnalysisState
        Needs the segments and the gauges' parameters (the toe box), or
        the segment offsets, gauge distances and bar wave speeds (the
        geometric box).
    ontology_manager : OntologyManager
        Unit conversion for the geometry.

    Returns
    -------
    tuple or None
        ``(region, bounds_t, bounds_r, centre)``: *centre* the v2 pair
        of a toe box, ``None`` for a geometric one; *bounds_r* ``(0, 0)``
        on an elastic test.  ``None`` when neither box can be built.
    """
    from .core.pulse_alignment import geometric_search_bounds

    toe = toe_search_bounds(state)
    if toe is not None:
        bounds_t, bounds_r, centre = toe
        return "toe", tuple(bounds_t), (0, 0) if state.is_elastic else tuple(bounds_r), tuple(centre)
    expected = expected_shifts(state, ontology_manager)
    if expected is None:
        return None
    bounds_t, bounds_r = geometric_search_bounds(expected, float(state.sampling_interval) * 1e-6)
    return "geometric", tuple(bounds_t), (0, 0) if state.is_elastic else tuple(bounds_r), None


def search_shifts(
    state: AnalysisState,
    *,
    bounds_t: tuple[int, int],
    bounds_r: tuple[int, int],
    seed: int,
    dt_ms: float | None = None,
    ensemble: bool = True,
    widen: bool = False,
) -> EnsembleAlignment:
    """Run the seeded shift search with the alignment form data's weights.

    The one search of the platform: the wizard's alignment page, the
    headless service and the acceptance checks' replays call it.  With
    *ensemble* it is the two-pass seeded ensemble
    (:meth:`~dynamat.mechanical.shpb.core.pulse_alignment.PulseAligner.align_ensemble`)
    on the box *bounds_t* / *bounds_r* (pass 1, seeds ``seed``...), the
    choice its pass-2 member nearest the pass-2 median; without, one
    seeded search on the box (the replay of a stored search; which one
    a re-run is, :func:`search_mode` decides).  Either
    way ``state.shift_search`` receives the shifts, the front index and
    the search's evidence
    (:func:`~dynamat.mechanical.shpb.io.shift_search.from_ensemble`: the
    passes, the chosen run's seed and fitness; its last pass's box and
    seed replay the choice with one seeded search).  The alignment form
    data (the inputs) is not changed.  Bounds pinned on every shift (set
    by hand) search one candidate.

    Parameters
    ----------
    state : AnalysisState
        Needs the segments, ``equipment_properties`` (incident bar wave
        speed, the two gauges' parameters: :func:`strain_factors`) and
        ``alignment_form_data`` (k-linear, the eight weights:
        :func:`alignment_weights`, the front threshold).
    bounds_t, bounds_r : tuple of (int, int)
        Search bounds (pass 1's box).  An elastic test searches T only;
        its *bounds_r* is written back unsearched.
    seed : int
        The (first) search seed (pass 1's ``dyn:hasFirstSeed``; the
        chosen run's is its ``dyn:hasSeed``).
    dt_ms : float or None, optional
        Time step in ms; ``None`` resolves it with :func:`resolve_dt_ms`.
    ensemble : bool, optional
        The two-pass ensemble (default) or one seeded search.
    widen : bool, optional
        Let the ensemble widen a pass-1 box whose median sits on a bound
        once (for a box chosen automatically; an operator's or a
        caller's box is not widened: its bound hit is an ask).

    Returns
    -------
    EnsembleAlignment
        The choice, the replay box and seed, every pass (members,
        medians, spreads) and the asks (``"bounds"``: the box excluded
        the optimum, the operator decides).  The chosen shifts are also
        applied to the state (aligned pulses, time axis) and recorded on
        ``state.shift_search``.
    """
    from dynamat.ontology.query import extract_numeric_value

    form = state.alignment_form_data if state.alignment_form_data is not None else {}
    state.alignment_form_data = form
    front_thresh = form_number(form, "hasFrontThreshold")
    wave_speed = extract_numeric_value(
        (state.equipment_properties or {}).get('incident_bar', {}).get('wave_speed')) or 1.0
    aligner = PulseAligner(
        bar_wave_speed=float(wave_speed), specimen_height=1.0,
        k_linear=float(form_number(form, "hasKLinear", _DEFAULT_K_LINEAR)), weights=alignment_weights(form),
        strain_factors=strain_factors(state.equipment_properties),
        **({} if front_thresh is None else {'front_threshold': float(front_thresh)}),
    )
    inc = state.segmented_pulses['incident']
    trs = state.segmented_pulses['transmitted']
    ref = None if state.is_elastic else state.segmented_pulses['reflected']
    dt_ms = resolve_dt_ms(state) if dt_ms is None else dt_ms
    time = np.arange(len(inc)) * dt_ms
    passes = {} if ensemble else {'n_pass1': 1, 'n_pass2': 0}
    result = aligner.align_ensemble(inc, trs, ref, time, tuple(bounds_t), tuple(bounds_r),
                                    seed=int(seed), widen=widen, **passes)
    a_inc, a_trs, a_ref = PulseAligner.apply_shifts(inc, trs, ref, result.shift_t, result.shift_r)
    front_idx = _finish_alignment(state, a_inc, a_trs, a_ref, dt_ms)
    fitness = aligner.fitness(result.shift_t, result.shift_r, inc, trs, ref)
    state.shift_search = SS.from_ensemble(result, ensemble=ensemble, fitness=fitness, front_index=front_idx,
                                          is_elastic=state.is_elastic)
    return result


def align_shifts(
    state: AnalysisState,
    *,
    mode: Literal['replay', 'search'],
    bounds_t: tuple[int, int],
    bounds_r: tuple[int, int],
    seed: int,
    widen: bool = False,
    stored: Any | None = None,
    dt_ms: float | None = None,
) -> EnsembleAlignment:
    """Run :func:`search_mode`'s verdict: the replay of a stored search, or the ensemble.

    The one execution the wizard's alignment page and the headless
    service share.  ``'search'``: the two-pass ensemble on the requested
    box (*bounds_t* / *bounds_r*, first seed *seed*, widened once when
    *widen*).  ``'replay'``: one seeded search on the stored choice's box
    and seed (:func:`~dynamat.mechanical.shpb.io.shift_search.replay_inputs`
    of *stored*; a legacy record's stored box and seed, *seed* when it
    stored none).  When the replay reproduces a stored search's chosen
    run (same shifts, same seed) the record keeps that search's evidence
    (its method, passes and uncertainties; only the front index is
    recomputed), so re-saving an analysis does not lose its ensemble;
    otherwise the replay is recorded as what ran, one seeded search.

    Parameters
    ----------
    state : AnalysisState
        As :func:`search_shifts`.
    mode : {'replay', 'search'}
        :func:`search_mode`'s verdict.
    bounds_t, bounds_r : tuple of (int, int)
        The requested (pass-1) box of a search.
    seed : int
        The first seed of a search (and of a replay with no stored seed).
    widen : bool, optional
        As :func:`search_shifts` (an automatic box only).
    stored : ShiftSearch or None, optional
        The record's search (``state.loaded_shift_search``); a replay
        needs it.
    dt_ms : float or None, optional
        As :func:`search_shifts`.

    Returns
    -------
    EnsembleAlignment
        :func:`search_shifts`' result; ``state.shift_search`` holds the
        record.
    """
    if mode == 'replay' and stored is not None:
        box_t, box_r, stored_seed = SS.replay_inputs(stored, state.alignment_form_data,
                                                     is_elastic=state.is_elastic)
        result = search_shifts(state, bounds_t=box_t, bounds_r=box_r,
                               seed=int(seed if stored_seed is None else stored_seed),
                               dt_ms=dt_ms, ensemble=False, widen=False)
        if (not stored.legacy and stored.searched and result.shifts == stored.shifts
                and int(result.seed) == stored.seed):
            # the stored computed search only: the caller sets the operator's shifts again
            state.shift_search = SS.with_front_index(
                SS.with_overrides(stored, None, None, is_elastic=state.is_elastic),
                state.shift_search.front_index)
        return result
    return search_shifts(state, bounds_t=bounds_t, bounds_r=bounds_r, seed=int(seed), dt_ms=dt_ms,
                         ensemble=True, widen=widen)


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


def response_end(state: Any) -> int | None:
    """The operator's end of the response, an exclusive index on the aligned segment; ``None``: the whole segment.

    ``dyn:hasResponseEndIndex`` from ``state.alignment_form_data``
    (:func:`~dynamat.mechanical.shpb.io.response_end.response_end_of`),
    never past the aligned segment.  An elastic bar-on-bar test has no
    specimen response: always ``None``.

    Parameters
    ----------
    state : AnalysisState or SHPBAnalysisState
        Any analysis state.

    Returns
    -------
    int or None
    """
    if getattr(state, "is_elastic", False):
        return None
    end = RE.response_end_of(getattr(state, "alignment_form_data", None))
    incident = (getattr(state, "aligned_pulses", None) or {}).get('incident')
    if end is not None and incident is not None:
        end = min(end, len(incident))
    return end


def response_end_problem(state: Any) -> str | None:
    """Why the response end cannot be used, or ``None`` (none set, or a usable one).

    The rule the alignment page and the headless service apply before an
    analysis is accepted: the end lies after t = 0 (the front index) and
    inside the segment, and only on a specimen test.

    Parameters
    ----------
    state : AnalysisState or SHPBAnalysisState
        After the alignment (``aligned_pulses``, ``shift_search``).

    Returns
    -------
    str or None
        The message to show.
    """
    end = RE.response_end_of(getattr(state, "alignment_form_data", None))
    if end is None:
        return None
    if getattr(state, "is_elastic", False):
        return "An elastic bar-on-bar test has no specimen response to end (dyn:hasResponseEndIndex)"
    incident = (getattr(state, "aligned_pulses", None) or {}).get('incident')
    if incident is not None and end > len(incident):
        return f"The response end {end} lies past the segment ({len(incident)} samples)"
    search = getattr(state, "shift_search", None)
    front = search.front_index if search is not None else None
    if front is not None and end <= int(front):
        return f"The response end {end} lies before t = 0 (sample {int(front)})"
    return None


def response_results(state: Any, *, si: bool = False) -> dict[str, Any]:
    """The results up to the response end: what the results page shows and the summaries read.

    Parameters
    ----------
    state : AnalysisState or SHPBAnalysisState
        After :func:`calculate`.
    si : bool, optional
        ``state.calculation_results_si`` instead of the display-unit
        ``state.calculation_results``.

    Returns
    -------
    dict
        Every series cut at :func:`response_end`
        (:func:`~dynamat.mechanical.shpb.io.response_end.cut_results`);
        the whole segment without an end.
    """
    results = state.calculation_results_si if si else state.calculation_results
    return RE.cut_results(results, response_end(state))


def evaluate_metrics(state: Any, ontology_manager: OntologyManager) -> Any:
    """Evaluate the test's trust card (the wizard's results page calls this too).

    A specimen test gets the full card
    (:func:`~dynamat.mechanical.shpb.metrics.evaluate_all` over
    :func:`~dynamat.mechanical.shpb.metrics.bridge.extract_metrics_inputs`);
    an elastic bar-on-bar test the reduced one
    (:func:`~dynamat.mechanical.shpb.metrics.evaluate_elastic` over
    :func:`~dynamat.mechanical.shpb.metrics.bridge.extract_elastic_metrics_inputs`:
    clipping, pulse separation, baseline, range, dispersion, the
    transmission coefficient ``TC`` the calibration certificate carries,
    transmitted SNR).

    Parameters
    ----------
    state : AnalysisState or SHPBAnalysisState
        After :func:`calculate` (``calculation_results_si`` set).
    ontology_manager : OntologyManager
        Unit conversion, namespaces.

    Returns
    -------
    MetricsResult
        Also written to ``state.metrics_result``; its
        ``dyn:ScienceTrustCard`` form data (computed on the test:
        ``dyn:<specimen>_SHPBTest``, an elastic test's ``dyn:<test_id>``,
        else the ``dyn:_val_equipment`` placeholder) to
        ``state.metrics_form_data``.
    """
    from .metrics import evaluate_all, evaluate_elastic
    from .metrics.bridge import (
        extract_elastic_metrics_inputs, extract_metrics_inputs, metrics_result_to_form_data,
    )

    if state.is_elastic:
        metrics_result = evaluate_elastic(**extract_elastic_metrics_inputs(state, ontology_manager))
        clean_id = state.test_id.replace('-', '_') if state.test_id else None
        test_uri = f"dyn:{clean_id}" if clean_id else "dyn:_val_equipment"
    else:
        metrics_result = evaluate_all(**extract_metrics_inputs(state, ontology_manager))
        clean_id = state.specimen_id.replace('-', '_') if state.specimen_id else None
        test_uri = f"dyn:{clean_id}_SHPBTest" if clean_id else "dyn:_val_equipment"
    state.metrics_result = metrics_result
    state.metrics_form_data = metrics_result_to_form_data(metrics_result, test_uri, ontology_manager)
    return metrics_result
