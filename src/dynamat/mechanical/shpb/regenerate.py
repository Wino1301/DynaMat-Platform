"""
Headless SHPB ``processed/`` regenerator.

Role
----
Rebuild a saved SHPB test's ``processed/`` signal files from ``raw/`` plus the
parameters persisted on its test TTL — without the GUI, and **without
re-running the stochastic alignment search**.  This is what makes a fresh
clone of the data repo usable: ``processed/`` is deliberately gitignored as
regenerable (see ``tools/gitea/data-repo/README.md``), so every specimen
arrives with TTLs referencing signal files that do not yet exist.

Not to be confused with :mod:`dynamat.mechanical.shpb.reprocess`, which does
the opposite: it *reads* ``processed/`` and rewrites per-series
``qudt:relativeStandardUncertainty`` literals onto the TTL.  This module
*writes* ``processed/`` and touches no triples at all.

How it stays faithful
---------------------
- **Stored shifts are applied, never re-derived.**
  :meth:`PulseAligner.apply_shifts` re-applies the integer shifts persisted on
  ``dyn:AlignmentParams`` (``hasTransmittedShiftValue`` /
  ``hasReflectedShiftValue``).  :meth:`PulseAligner.align` — an unseeded
  ``scipy.optimize.differential_evolution`` search — is never called:
  re-running it yields different shifts and drifts every derived metric.
- **Every other parameter comes off the TTL too**, through the one
  :class:`TestTTLLoader` the wizard uses, so a regenerated file reflects the
  analysis that was actually performed rather than current defaults.
- **The time base is the stored ``dyn:hasSamplingInterval``**, because that
  is what the wizard aligned with — see :func:`_resolve_dt_ms` for when the
  raw column overrides it, and for the +4% bias the literal's rounding bakes
  into every time-integrated column.
- **Raw channels resolve by canonical name**, not by the TTL's
  ``dyn:hasColumnName`` — see :func:`resolve_raw_column`.
- **Equipment resolves through the one :func:`resolve_equipment`** the
  equipment page uses.
- **Nothing is written unless the whole chain succeeds**, and never without
  ``apply=True``.

Selection modes
---------------
``--regenerate`` takes exactly one of ``--all``, ``--missing`` (specimens
with no ``processed/`` output — the fresh-clone case), or ``--single-runs
ID [ID ...]``.  Sweeping everything on every invocation re-derives work
already on disk and re-opens the gate on archives nobody asked to touch.

Reproducibility gate
--------------------
When a ``processed/`` file is already present, ``--regenerate`` compares
against it rather than overwriting blind, and refuses to write on mismatch.
That comparison is only as good as the reference: see
:data:`GATE_TOLERANCE` and the caveat in :func:`compare_to_existing`.

Since 2026-10-13 segmentation zero-fills the samples its centring move
vacates instead of rolling them round to the other end
(:meth:`PulseDetector.segment`).  Files written before carry the wrapped
samples, so a dry run over the 2026-10-13 tree agrees with 14 stored
files where it agreed with 74; the other 60 differ in the columns that
integrate over the segment ends (``true_stress_3w``,
``work_hardening_rate_*``).  The regenerated values are the corrected
ones; the gate still refuses until ``--force``.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — the test instance carrying every parameter
- ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams`` /
  ``dyn:AlignmentParams`` — the per-stage parameters replayed
- ``dyn:performedOn`` — links the test to its specimen

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the single TTL→params parser
- :mod:`dynamat.mechanical.shpb.io.equipment_resolver` — the single equipment
  resolver
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — ``apply_shifts``
- :mod:`dynamat.mechanical.shpb.reprocess` — the uncertainty reprocessor
- :mod:`dynamat.__main__` — exposes this via ``dynamat --regenerate``
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from rdflib import Graph, Namespace
from rdflib.namespace import RDF

from .core import PulseDetector, PulseAligner
from .io import TestTTLLoader, build_calculator, resolve_equipment
from .io.sampling import measure_sampling_interval
from .io.specimen_loader import SpecimenLoader

if TYPE_CHECKING:
    from dynamat.ontology import OntologyManager

logger = logging.getLogger(__name__)

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_DYN = Namespace(_DYN_NS)

# Max tolerated relative error against an existing processed file before a
# rewrite is refused.  Mirrors `reprocess._GATE_TOLERANCE`.
GATE_TOLERANCE = 1e-4

# Headline derived array — reported first and used as the single-column
# summary, but the gate compares every shared column, not just this one.
GATE_COLUMN = "stress_1w"

# Calculator output keys → the semantic names written to `processed/`.
# Must match `results_page._calculate_results`, which is what wrote every
# existing file and what `reprocess` reads back.
_WINDOWED_RENAME = {
    'time': 'time_windowed',
    'incident': 'incident_windowed',
    'transmitted': 'transmitted_windowed',
    'reflected': 'reflected_windowed',
}

# Which raw channel each pulse is detected on.  The reflected wave travels
# back up the incident bar, so it is recorded by the incident gauge.
_PULSE_SOURCE_CHANNEL = {
    'incident': 'incident',
    'reflected': 'incident',
    'transmitted': 'transmitted',
}

_DEFAULT_PULSE_POINTS = 15000
_DEFAULT_K_TRIALS = "6000,4000,2000"

# Time-unit local name → milliseconds, the unit PulseAligner works in.
_TO_MS = {
    'SEC': 1e3, 'MilliSEC': 1.0, 'MicroSEC': 1e-3, 'NanoSEC': 1e-6,
}

# Past this ratio the stored `hasSamplingInterval` is not a rounding of the
# real spacing but a different quantity — in practice a pre-migration literal
# recorded in the wrong unit (12.5 μs where 0.0125 μs was meant, a factor of
# 1000).  Below it, the stored value is a lossy copy of the same number and is
# what the archive was computed from, so it wins.  See `_resolve_dt_ms`.
_DT_UNUSABLE_RATIO = 100.0

# Warn — but still prefer the stored literal — past this much disagreement.
_DT_DISAGREEMENT_RATIO = 1.01

# The canonical raw-CSV columns.  `CSVDataHandler.REQUIRED_COLUMNS` is the
# same list: `export_page` renames the imported frame to these names before
# writing `raw/`, so the stored copy is always canonical regardless of what
# the DAQ called its channels.
_CANONICAL_COLUMNS = ('time', 'incident', 'transmitted')


@dataclass
class RegenState:
    """Headless :class:`SHPBStateLike` container plus the pipeline's scratch.

    The parser populates the first block; the stages below fill the rest.
    Deliberately not the wizard's ``SHPBAnalysisState`` — that lives in the
    GUI package, and importing it here would invert the layering.
    """

    # -- written by TestTTLLoader ---------------------------------------
    raw_df: pd.DataFrame | None = None
    csv_file_path: Path | None = None
    total_samples: int | None = None
    column_mapping: dict[str, str] = field(default_factory=dict)
    gauge_mapping: dict[str, str | None] = field(default_factory=dict)
    sampling_interval: float | None = None       # microseconds (μs)
    raw_file_metadata: dict[str, Any] | None = None
    daq_config: dict[str, dict[str, Any]] | None = None
    equipment_form_data: dict[str, Any] | None = None
    detection_form_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    segmentation_form_data: dict[str, Any] | None = None
    alignment_form_data: dict[str, Any] | None = None
    metrics_form_data: dict[str, Any] | None = None
    equilibrium_form_data: dict[str, Any] | None = None
    export_form_data: dict[str, Any] | None = None
    test_id: str | None = None
    _loaded_from_previous: bool = False
    loaded_test_ttl: Path | None = None

    # -- filled by the regeneration stages -------------------------------
    raw_dt_ms: float | None = None
    """Sample spacing measured off the raw time column, in milliseconds."""
    is_elastic: bool = False
    specimen_uri: str | None = None
    specimen_data: dict[str, Any] | None = None
    equipment_properties: dict[str, Any] | None = None
    pulse_windows: dict[str, tuple] = field(default_factory=dict)
    segmented_pulses: dict[str, np.ndarray] = field(default_factory=dict)
    aligned_pulses: dict[str, np.ndarray | None] = field(default_factory=dict)
    time_vector: np.ndarray | None = None


@dataclass
class RegenerateResult:
    """Outcome for one specimen."""

    specimen_id: str
    written: list = field(default_factory=list)
    rows: int | None = None
    columns: int | None = None
    gate: "GateReport" | None = None
    skipped: str | None = None
    """Reason the specimen was skipped, or ``None`` when it was processed."""

    @property
    def ok(self) -> bool:
        """True when the specimen was regenerated rather than skipped."""
        return self.skipped is None

    @property
    def gate_max_rel_error(self) -> float | None:
        """Worst relative error across compared columns, if a gate ran."""
        return self.gate.max_error if self.gate else None


# ----------------------------------------------------------------------
# Parameter extraction
# ----------------------------------------------------------------------

def _local(value: Any) -> str:
    """Local name of a URI-ish value; ``''`` for None."""
    return str(value or "").rsplit("#", 1)[-1].rsplit("/", 1)[-1]


def _polarity(value: Any) -> str:
    """``dyn:TensilePolarity`` / ``'tensile'`` → ``'tensile'``."""
    return "tensile" if "tensile" in _local(value).lower() else "compressive"


def _metric(value: Any) -> str:
    """``dyn:PeakMetric`` / ``'peak'`` → ``'peak'``, else ``'median'``."""
    return "peak" if "peak" in _local(value).lower() else "median"


def _k_trials(value: Any) -> tuple:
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
    return tuple(out) or tuple(
        float(v) for v in _DEFAULT_K_TRIALS.split(",")
    )


def _num(props: dict[str, Any], name: str, default=None):
    """Read a numeric parameter, unwrapping a QuantityValue dict."""
    value = props.get(f"{_DYN_NS}{name}", default)
    if isinstance(value, dict):
        value = value.get("value", default)
    return value


# ----------------------------------------------------------------------
# Stages
# ----------------------------------------------------------------------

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


def _segment_points(state: RegenState) -> int:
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
    stored = _num(seg, "hasSegmentPoints")
    if stored is None:
        stored = _num(state.alignment_form_data or {}, "hasCenteredSegmentPoints")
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


def _detect_and_segment(state: RegenState, pulse_types) -> None:
    """Replay detection + segmentation using the TTL's stored parameters."""
    seg = state.segmentation_form_data or {}
    n_points = _segment_points(state)
    thresh_ratio = float(_num(seg, "hasSegmentThreshold", 0.01))
    sign_tolerance = float(_num(seg, "hasSegmentSignTolerance", 0.0) or 0.0)

    for pulse in pulse_types:
        det = state.detection_form_data.get(pulse)
        if not det:
            raise ValueError(f"no detection parameters for the {pulse} pulse")

        channel = _PULSE_SOURCE_CHANNEL[pulse]
        column = resolve_raw_column(state.raw_df, channel, state.column_mapping)
        if column is None:
            raise ValueError(
                f"raw column for {channel!r} missing from the CSV "
                f"(columns: {list(state.raw_df.columns)})"
            )
        signal = state.raw_df[column].to_numpy()

        pulse_points = int(_num(det, "hasPulsePoints", _DEFAULT_PULSE_POINTS))
        polarity = _polarity(det.get(f"{_DYN_NS}hasDetectionPolarity"))
        min_sep = _num(det, "hasMinSeparation")

        detector = PulseDetector(
            pulse_points=pulse_points,
            k_trials=_k_trials(det.get(f"{_DYN_NS}hasKTrials")),
            polarity=polarity,
            min_separation=int(min_sep) if min_sep is not None else None,
        )
        window = detector.find_window(
            signal,
            lower_bound=_as_int(_num(det, "hasDetectionLowerBound")),
            upper_bound=_as_int(_num(det, "hasDetectionUpperBound")),
            metric=_metric(det.get(f"{_DYN_NS}hasSelectionMetric")),
        )
        state.pulse_windows[pulse] = window
        state.segmented_pulses[pulse] = detector.segment_and_center(
            signal, window, n_points,
            polarity=polarity,
            thresh_ratio=thresh_ratio,
            sign_tolerance=sign_tolerance,
        )


def _as_int(value):
    return int(value) if value is not None else None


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

    local = _local(series_unit)
    factor = _TO_MS.get(local)
    if factor is None:
        if local:
            logger.warning(
                "Unrecognised raw time unit %r — assuming milliseconds", local,
            )
        factor = 1.0
    return step * factor


def _resolve_dt_ms(state: RegenState) -> float:
    """Sample spacing for the aligned time axis, in milliseconds.

    Prefers ``dyn:hasSamplingInterval``, with the raw time column as a
    **guard** rather than as the primary source.

    This module reproduces an archive, and the archive is what the wizard
    computed.  On the re-analysis path the wizard reads its time base from
    ``state.sampling_interval`` (``alignment_page`` line 366), which on a
    reload comes straight off this literal — so the literal, rounding and
    all, is precisely what produced the stored ``processed/`` files.
    Substituting a more accurate value makes the output *more correct* and
    *less reproducible*; regenerating the archive is not the place to make
    that trade, and doing it silently would rewrite history.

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


def _align(state: RegenState) -> None:
    """Apply the **stored** shifts and rebuild the aligned time axis.

    :meth:`PulseAligner.align` is never called here — that is the whole point
    of the module.  See the module docstring.
    """
    align_form = state.alignment_form_data or {}
    shift_t = _as_int(_num(align_form, "hasTransmittedShiftValue"))
    shift_r = _as_int(_num(align_form, "hasReflectedShiftValue")) or 0
    if shift_t is None:
        raise ValueError(
            "no stored dyn:hasTransmittedShiftValue — refusing to re-run the "
            "stochastic alignment search"
        )

    incident = state.segmented_pulses['incident']
    transmitted = state.segmented_pulses['transmitted']
    reflected = state.segmented_pulses.get('reflected')

    inc, trs, ref = PulseAligner.apply_shifts(
        incident, transmitted, reflected, shift_t=shift_t, shift_r=shift_r,
    )
    state.aligned_pulses = {'incident': inc, 'transmitted': trs}
    if not state.is_elastic:
        state.aligned_pulses['reflected'] = ref

    dt_ms = _resolve_dt_ms(state)

    front_thresh = _num(align_form, "hasFrontThreshold")
    kwargs = {} if front_thresh is None else {'front_thresh': float(front_thresh)}
    time_aligned, _front_idx = PulseAligner.compute_aligned_time(
        inc, dt_ms, **kwargs
    )
    state.time_vector = time_aligned


def _calculate(state: RegenState, ontology_manager) -> dict[str, Any]:
    """Run the stress/strain calculation and convert to the stored units.

    Mirrors ``results_page._calculate_results``: the calculator returns SI,
    and each array is converted back to its series-metadata display unit
    under the semantic ``*_windowed`` names.  Existing ``processed/`` files
    and :mod:`~dynamat.mechanical.shpb.reprocess` both assume that shape.
    """
    from .io.series_config import (
        get_series_metadata, get_windowed_series_metadata,
    )

    calculator, incident, transmitted, reflected, time_si, converter = (
        build_calculator(
            equipment=state.equipment_properties,
            specimen_data=state.specimen_data,
            aligned_pulses=state.aligned_pulses,
            time_vector=state.time_vector,
            ontology_manager=ontology_manager,
            is_elastic=state.is_elastic,
        )
    )
    results_si = calculator.calculate(incident, transmitted, reflected, time_si)

    series_meta = get_series_metadata(ontology_manager)
    windowed_meta = get_windowed_series_metadata(ontology_manager)
    rename = dict(_WINDOWED_RENAME)
    if state.is_elastic:
        rename.pop('reflected', None)

    results: dict[str, Any] = {}
    for key, arr in results_si.items():
        out_key = rename.get(key, key)
        meta = series_meta.get(key) or windowed_meta.get(out_key)
        if meta and meta.get('unit') and hasattr(arr, '__len__'):
            results[out_key] = converter.array_from_si(arr, meta['unit'])
        else:
            results[out_key] = arr
    return results


@dataclass
class GateReport:
    """Column-by-column comparison against an existing ``processed/`` file.

    ``decided`` distinguishes "compared and agreed" from "could not
    compare" — the caller reads a clean report as clearance to write, so
    the two must never collapse into the same value.
    """

    reference: Path | None = None
    per_column: dict[str, float] = field(default_factory=dict)
    """Max relative error per shared column."""
    only_in_reference: list = field(default_factory=list)
    only_in_regenerated: list = field(default_factory=list)
    length_mismatch: tuple | None = None
    unreadable: str | None = None

    @property
    def decided(self) -> bool:
        """True when at least one column was actually compared."""
        return bool(self.per_column)

    @property
    def max_error(self) -> float | None:
        """Largest per-column relative error, or None when nothing was compared."""
        return max(self.per_column.values()) if self.per_column else None

    @property
    def worst_column(self) -> str | None:
        """Name of the column carrying :attr:`max_error`, or None if empty."""
        if not self.per_column:
            return None
        return max(self.per_column, key=self.per_column.get)

    def drifted(self, tolerance: float = GATE_TOLERANCE) -> dict[str, float]:
        """Columns exceeding *tolerance*, worst first."""
        over = {k: v for k, v in self.per_column.items() if v > tolerance}
        return dict(sorted(over.items(), key=lambda kv: kv[1], reverse=True))

    def summary(self, tolerance: float = GATE_TOLERANCE) -> str:
        """One-line human summary."""
        if self.unreadable:
            return f"reference unreadable ({self.unreadable})"
        if self.length_mismatch:
            return (
                f"row count differs (reference {self.length_mismatch[0]} vs "
                f"regenerated {self.length_mismatch[1]})"
            )
        if not self.decided:
            return "no shared columns to compare"
        over = self.drifted(tolerance)
        if not over:
            return (
                f"{len(self.per_column)} columns agree "
                f"(max {self.max_error:.1e} on {self.worst_column})"
            )
        head = ", ".join(f"{k} {v:.1e}" for k, v in list(over.items())[:3])
        more = f" (+{len(over) - 3} more)" if len(over) > 3 else ""
        return f"{len(over)}/{len(self.per_column)} columns drifted: {head}{more}"


def _max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Max deviation between two signals, normalised by the reference's peak.

    Normalised **per column, by ``max|a|``** rather than pointwise.  These are
    signals that start at zero and cross zero: a pointwise ``|a-b|/|a|``
    reports 1.0 wherever the reference is small and the regenerated value is
    0, and explodes to ~1e308 next to a denormal — swamping the real
    discrepancy with noise from the quiet part of the trace.  Peak
    normalisation asks the question that matters: how large is the worst
    disagreement relative to the size of the signal?

    NaN appears legitimately in derived columns (a true-strain log domain,
    for instance), so a shared NaN is agreement — but a NaN on only one side
    is a real difference and reports ``inf`` rather than being dropped.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if (np.isnan(a) ^ np.isnan(b)).any():
        return float("inf")
    keep = ~(np.isnan(a) & np.isnan(b))
    if not keep.any():
        return 0.0
    a, b = a[keep], b[keep]

    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak == 0.0:
        # An all-zero reference: any nonzero regenerated value is total
        # disagreement, matching zeros are agreement.
        return 0.0 if np.allclose(b, 0.0) else float("inf")
    return float(np.max(np.abs(a - b)) / peak)


def gate_refusal(
    gate: "GateReport", reference: Path, *, force: bool,
    tolerance: float = GATE_TOLERANCE,
) -> str | None:
    """Why the write is refused, or ``None`` to allow it.

    Two distinct refusals, and collapsing them is how a stale reference
    becomes an unnoticed overwrite:

    - **Undecided.**  Unreadable reference, no shared columns, or a
      different row count — the comparison never ran, so nothing cleared the
      write.  "Could not compare" must not read as "compared and agreed";
      before this check a 15000-row regeneration sailed past a 25000-row
      archive reporting ``OK``.
    - **Drifted.**  The comparison ran and disagreed past *tolerance*.

    ``force`` overrides both, for when the reference is the stale side.

    Parameters
    ----------
    gate : GateReport
        Outcome of comparing the regenerated frame against *reference*.
    reference : pathlib.Path
        The existing processed CSV the regeneration would overwrite; only its
        name is used, for the message.
    force : bool, keyword-only
        Override both refusals and allow the write.
    tolerance : float, optional
        Relative-error threshold above which a column counts as drifted.
        Defaults to :data:`GATE_TOLERANCE`.

    Returns
    -------
    str or None
        A human-readable refusal reason, or ``None`` when the write may proceed.
    """
    if force:
        return None
    if not gate.decided:
        return (
            f"gate vs {reference.name}: {gate.summary()} — the comparison "
            f"did not run, refusing to overwrite (pass --force to write "
            f"anyway)"
        )
    if gate.drifted(tolerance):
        return (
            f"gate vs {reference.name}: {gate.summary()} — refusing to "
            f"overwrite (pass --force if the reference is the stale one)"
        )
    return None


def compare_to_existing(frame: pd.DataFrame, existing: Path) -> GateReport:
    """Compare every shared column against an existing processed file.

    .. warning::
       This is a reproducibility check against **that file**, nothing more.
       A reference written by a superseded version of the analysis will
       disagree with a correct regeneration; a drift means "these two
       disagree", not "the regeneration is wrong".  Interpreting it the
       other way round is how a stale golden set silently becomes the
       specification.

    Parameters
    ----------
    frame : pandas.DataFrame
        The freshly regenerated processed frame.
    existing : pathlib.Path
        Reference file to compare against; ``.parquet`` is read as parquet,
        anything else as CSV.

    Returns
    -------
    GateReport
        Per-column relative errors plus the reasons the comparison could not
        run — unreadable reference, row-count mismatch, or non-shared columns.
        An undecided report is distinct from an agreeing one; see
        :func:`gate_refusal`.
    """
    report = GateReport(reference=existing)
    try:
        ref = (
            pd.read_parquet(existing) if existing.suffix == ".parquet"
            else pd.read_csv(existing)
        )
    except Exception as exc:
        logger.warning("Could not read %s for comparison: %s", existing, exc)
        report.unreadable = str(exc).splitlines()[0]
        return report

    if len(ref) != len(frame):
        report.length_mismatch = (len(ref), len(frame))
        logger.warning(
            "Row count differs (%s vs %s) — comparison skipped",
            len(ref), len(frame),
        )
        return report

    shared = [c for c in ref.columns if c in frame.columns]
    report.only_in_reference = [c for c in ref.columns if c not in frame.columns]
    report.only_in_regenerated = [c for c in frame.columns if c not in ref.columns]

    for column in shared:
        try:
            report.per_column[column] = _max_rel_error(
                ref[column].to_numpy(), frame[column].to_numpy(),
            )
        except (TypeError, ValueError):
            # Non-numeric column — nothing meaningful to diff.
            continue

    if not report.decided:
        logger.warning("No comparable columns in %s", existing)
    return report


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------

def regenerate_specimen(
    specimen_id: str,
    ontology_manager: "OntologyManager",
    *,
    apply: bool = False,
    specimens_dir: Path | None = None,
    force: bool = False,
    specimen_loader: SpecimenLoader | None = None,
) -> RegenerateResult:
    """Regenerate one specimen's ``processed/`` files from ``raw/`` + TTL.

    Parameters
    ----------
    specimen_id : str
        Specimen folder name, e.g. ``DYNML-SS316-0040``.
    ontology_manager : OntologyManager
        Supplies equipment / specimen queries and series-unit metadata.
    apply : bool, default False
        Write the files.  When ``False`` everything is computed and gated,
        and nothing touches disk.
    specimens_dir : Path, optional
        Root holding specimen folders.  Defaults to ``Config.SPECIMENS_DIR``.
    force : bool, default False
        Write even when the reproducibility gate reports a mismatch against
        an existing file, or could not run at all.  Needed when the reference
        predates a deliberate analysis change.
    specimen_loader : SpecimenLoader, optional
        A pre-loaded loader to reuse.  Building one parses every specimen TTL
        in the tree (341 files, ~7.5 s), which is invariant across specimens —
        constructing it per call made a sweep quadratic in tree size and
        accounted for roughly two thirds of ``--regenerate --all``'s runtime.
        Omit it and one is built per call, which is right for a single
        specimen.

    Returns
    -------
    RegenerateResult
    """
    result = RegenerateResult(specimen_id=specimen_id)

    specimens_dir = _specimens_root(specimens_dir)
    specimen_dir = Path(specimens_dir) / specimen_id
    if not specimen_dir.is_dir():
        result.skipped = "specimen folder not found"
        return result

    test_ttls = sorted(specimen_dir.glob("*SHPBTest*.ttl"))
    if not test_ttls:
        result.skipped = "no SHPB test TTL"
        return result
    test_ttl = test_ttls[0]

    try:
        state = RegenState()
        loader = TestTTLLoader(qudt_manager=getattr(ontology_manager, "qudt_manager", None))
        if not loader.load(test_ttl, state):
            result.skipped = "test TTL failed to parse"
            return result
        if state.raw_df is None:
            result.skipped = "raw signal CSV not found"
            return result

        graph = Graph()
        graph.parse(str(test_ttl), format="turtle")
        state.is_elastic = _is_elastic(graph)
        state.specimen_uri = _specimen_uri(graph)
        state.raw_dt_ms = measure_raw_dt_ms(
            state.raw_df,
            resolve_raw_column(state.raw_df, 'time', state.column_mapping),
            _time_series_unit(graph),
        )

        if specimen_loader is None:
            specimen_loader = SpecimenLoader(ontology_manager)
            specimen_loader.load_specimen_files()
        if state.specimen_uri and not state.is_elastic:
            state.specimen_data = _load_specimen_data(
                state.specimen_uri, ontology_manager
            )
            if not state.specimen_data:
                result.skipped = (
                    f"specimen {state.specimen_uri.rsplit('#', 1)[-1]} not "
                    f"found in the instance index"
                )
                return result

        state.equipment_properties = resolve_equipment(
            equipment_form_data=state.equipment_form_data,
            gauge_mapping=state.gauge_mapping,
            specimen_loader=specimen_loader,
        )
        if state.equipment_properties is None:
            result.skipped = "equipment could not be resolved"
            return result

        pulses = ('incident', 'transmitted') if state.is_elastic else (
            'incident', 'transmitted', 'reflected'
        )
        _detect_and_segment(state, pulses)
        _align(state)
        results = _calculate(state, ontology_manager)

    except Exception as exc:
        logger.exception("Regeneration failed for %s", specimen_id)
        result.skipped = f"{type(exc).__name__}: {exc}"
        return result

    series = {k: v for k, v in results.items() if hasattr(v, '__len__')}
    frame = pd.DataFrame(series)
    result.rows, result.columns = len(frame), len(frame.columns)

    # `export_page` writes processed/ under the hyphen-free test id
    # (`test_id_clean = test_id.replace('-', '_')`).  Matching that is what
    # makes the gate find its reference: 16 specimens in the synced tree
    # carry a hyphenated dyn:hasTestID, and against the raw id every one of
    # them silently found no reference, skipped the gate, reported OK, and
    # would have written a duplicate under a second name.
    test_id = (state.test_id or test_ttl.stem).replace('-', '_')
    processed_dir = specimen_dir / "processed"
    csv_path = processed_dir / f"{test_id}_processed.csv"
    parquet_path = processed_dir / f"{test_id}_processed.parquet"

    reference = parquet_path if parquet_path.exists() else (
        csv_path if csv_path.exists() else None
    )
    if reference is not None:
        result.gate = compare_to_existing(frame, reference)
        refusal = gate_refusal(result.gate, reference, force=force)
        if refusal is not None:
            result.skipped = refusal
            return result

    if not apply:
        return result

    processed_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_path, index=False, float_format='%.6e')
    result.written.append(csv_path)
    try:
        frame.to_parquet(
            parquet_path, engine="pyarrow", compression="snappy",
            row_group_size=10000, index=False,
        )
        result.written.append(parquet_path)
    except ImportError:
        logger.warning("pyarrow not installed — Parquet twin skipped")
    return result


def _is_elastic(graph: Graph) -> bool:
    """True for a bar-on-bar calibration test (no specimen in the load path)."""
    for _ in graph.subjects(RDF.type, _DYN.SHPBElastic):
        return True
    for obj in graph.objects(None, _DYN.hasTestType):
        if "elastic" in _local(obj).lower():
            return True
    return False


def _specimens_root(specimens_dir: Path | None = None) -> Path:
    if specimens_dir is None:
        from ...config import Config
        specimens_dir = Path(Config.SPECIMENS_DIR)
    return Path(specimens_dir)


def discover_specimens(specimens_dir: Path | None = None) -> list:
    """Every specimen folder holding an SHPB test TTL, sorted.

    Backs ``--regenerate --all``: a fresh clone needs the whole tree rebuilt,
    and naming 157 specimens by hand is not a workflow.
    """
    specimens_dir = _specimens_root(specimens_dir)
    if not specimens_dir.is_dir():
        return []
    return sorted(
        d.name for d in specimens_dir.iterdir()
        if d.is_dir() and any(d.glob("*SHPBTest*.ttl"))
    )


def has_processed_output(
    specimen_id: str, specimens_dir: Path | None = None,
) -> bool:
    """True when *specimen_id* already holds a ``processed/`` signal file.

    Any ``*_processed.csv`` / ``*_processed.parquet`` counts, rather than the
    exact name :func:`regenerate_specimen` would write.  The two differ
    whenever ``dyn:hasTestID`` is hyphenated, and the question here is "has
    this specimen been processed at all", not "does the name match" — the
    stricter check would re-run 16 specimens that are already complete and
    write them under a second name.
    """
    processed = _specimens_root(specimens_dir) / specimen_id / "processed"
    if not processed.is_dir():
        return False
    return any(
        f.is_file() and f.suffix in ('.csv', '.parquet')
        and f.stem.endswith('_processed')
        for f in processed.iterdir()
    )


def discover_missing(specimens_dir: Path | None = None) -> list:
    """Specimens with an SHPB test TTL but no ``processed/`` output.

    Backs ``--regenerate --missing``, the fresh-clone workflow: ``processed/``
    is gitignored as regenerable, so a new clone arrives with every TTL
    referencing signal files that do not exist.  Re-running the whole tree to
    fill those gaps re-derives work that is already on disk and re-opens the
    gate on archives nobody asked to touch.
    """
    return [
        s for s in discover_specimens(specimens_dir)
        if not has_processed_output(s, specimens_dir)
    ]


def _load_specimen_data(specimen_uri: str, ontology_manager) -> dict[str, Any] | None:
    """Specimen properties, flat-keyed by full ``dyn:`` URI.

    :func:`build_calculator` reads ``dyn:hasOriginalCrossSection`` /
    ``dyn:hasOriginalHeight`` / ``dyn:hasMaterial`` off this dict, so it needs
    the flat shape from :meth:`InstanceQueryBuilder.load_full_instance_data` —
    the same source the specimen-selection page uses.  ``SpecimenLoader``'s
    ``get_specimen_data`` returns a *bucketed* dict
    (``dimensions`` / ``material`` / …) and is not interchangeable here.
    """
    from ...config import config

    builder = ontology_manager.get_instance_index(
        config.specimen_roots(), f"{_DYN_NS}Specimen", "*_specimen.ttl",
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


def _time_series_unit(graph: Graph) -> str | None:
    """``dyn:hasSeriesUnit`` of the raw Time signal, if declared."""
    for signal in graph.subjects(RDF.type, _DYN.RawSignal):
        for series_type in graph.objects(signal, _DYN.hasSeriesType):
            if _local(series_type) != "Time":
                continue
            for unit in graph.objects(signal, _DYN.hasSeriesUnit):
                return str(unit)
    return None


def _specimen_uri(graph: Graph) -> str | None:
    """The ``dyn:performedOn`` specimen, if the test names one."""
    for obj in graph.objects(None, _DYN.performedOn):
        return str(obj)
    return None
