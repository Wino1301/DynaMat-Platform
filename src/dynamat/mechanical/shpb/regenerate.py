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
  test (``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift``; a
  legacy record's ``dyn:hasTransmittedShiftValue`` /
  ``dyn:hasReflectedShiftValue``, read by the loader into
  ``state.shift_search``).  :meth:`PulseAligner.align` — an unseeded
  ``scipy.optimize.differential_evolution`` search — is never called:
  re-running it yields different shifts and drifts every derived metric.
- **Every other parameter comes off the TTL too**, through the one
  :class:`TestTTLLoader` the wizard uses, so a regenerated file reflects the
  analysis that was actually performed rather than current defaults.
- **The bar wave speed is the record's** (``dyn:hasPulseSpeed``), not
  today's catalog value.  The catalog value is a consensus of the elastic
  tests and moves as they come in, and every strain, strain-rate and
  face-velocity column scales with it.  A record without one falls back to
  the catalog and says so (:attr:`RegenerateResult.wave_speed_from_catalog`).
- **Windows are re-detected and checked against the stored indices**
  (the stored computed ``dyn:PulseWindow``, else the stored window, legacy
  ``dyn:hasStartIndex`` / ``dyn:hasEndIndex``).  A difference is reported
  (:attr:`RegenerateResult.window_mismatch`, a ``WARN`` line from the CLI)
  and the window the record applied is used (the operator's, else the
  computed one): it is what the archive was computed from.  On the
  2026-10-13 tree 4 windows of 160 tests re-detect one sample off.
- **The stages are the shared pipeline** (:mod:`.pipeline`): the same
  state, detection, segmentation, stored-shift alignment and calculation
  the headless SHPB service runs.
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

Checksums
---------
A record holds the checksum of the processed CSV it was written with
(``dyn:hasChecksum``).  The regenerated CSV is compared with it
(:attr:`RegenerateResult.csv_status`), also when there is no processed file
on disk to compare with; so is the raw CSV it was computed from
(:attr:`RegenerateResult.raw_status`).  Both are only reported: the write
goes on, and the record is not touched, so the mismatch stays visible.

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
- ``dyn:hasPulseSpeed`` — the bar wave speed the analysis used
- ``dyn:hasChecksum`` — of the raw and processed CSV, compared (the
  processed CSV's node is found by ``dyn:hasFileName``: its own name
  carries the version)

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.ttl_loader` — the single TTL→params parser
- :mod:`dynamat.mechanical.shpb.io.equipment_resolver` — the single equipment
  resolver
- :mod:`dynamat.mechanical.shpb.pipeline` — the state and the stages
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — ``apply_shifts``
- :mod:`dynamat.mechanical.shpb.io.processed_files` — the files' format,
  shared with the export
- :mod:`dynamat.ontology.payload_checksum` — the comparison
- :mod:`dynamat.mechanical.shpb.reprocess` — the uncertainty reprocessor
- :mod:`dynamat.cli` — exposes this via ``dynamat --regenerate``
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

from dynamat.ontology.payload_checksum import (
    NOT_RECORDED,
    FileStatus,
    compare,
    digest_bytes,
    recorded_checksums,
)

from . import pipeline
from .core import PulseAligner  # noqa: F401  (tests patch regenerate.PulseAligner)
from .io import TestTTLLoader, processed_files, resolve_equipment
from .io.specimen_loader import SpecimenLoader
from .pipeline import (
    PULSE_SOURCE_CHANNEL,
    WINDOWED_RENAME,
    AnalysisState,
    apply_stored_shifts,
    as_int,
    calculate,
    detect_windows,
    form_number,
    k_trials_of,
    load_specimen_data,
    local_name,
    measure_raw_dt_ms,
    metric_of,
    polarity_of,
    resolve_dt_ms,
    resolve_raw_column,
    segment_points,
    effective_windows,
    segment_pulses,
)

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

# The canonical raw-CSV columns.  `CSVDataHandler.REQUIRED_COLUMNS` is the
# same list: `export_page` renames the imported frame to these names before
# writing `raw/`, so the stored copy is always canonical regardless of what
# the DAQ called its channels.
_CANONICAL_COLUMNS = ('time', 'incident', 'transmitted')

# The pipeline state and stages this module runs (dynamat.mechanical.shpb.
# pipeline, shared with the headless SHPB service).  The old private names
# stay as aliases: the regenerate tests and the corpus probes use them.
RegenState = AnalysisState
_WINDOWED_RENAME = WINDOWED_RENAME
_PULSE_SOURCE_CHANNEL = PULSE_SOURCE_CHANNEL
_DEFAULT_PULSE_POINTS = pipeline._DEFAULT_PULSE_POINTS
_DEFAULT_K_TRIALS = pipeline._DEFAULT_K_TRIALS
_local = local_name
_polarity = polarity_of
_metric = metric_of
_k_trials = k_trials_of
_num = form_number
_as_int = as_int
_segment_points = segment_points
_resolve_dt_ms = resolve_dt_ms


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
    window_mismatch: dict[str, tuple] = field(default_factory=dict)
    """Pulse -> (re-detected, stored) window, for each that differs."""
    wave_speed_from_catalog: bool = False
    """True when the record has no wave speed, so today's catalog value was used."""
    raw_status: FileStatus = NOT_RECORDED
    """The raw CSV against the record's checksum."""
    csv_status: FileStatus = NOT_RECORDED
    """The regenerated processed CSV against the record's checksum."""

    @property
    def ok(self) -> bool:
        """True when the specimen was regenerated rather than skipped."""
        return self.skipped is None

    @property
    def gate_max_rel_error(self) -> float | None:
        """Worst relative error across compared columns, if a gate ran."""
        return self.gate.max_error if self.gate else None


def _detect_and_segment(state: AnalysisState, pulse_types) -> dict[str, tuple]:
    """Re-detect each window, compare it with the stored one, segment on the applied one.

    The re-detection is compared with the stored computed window (the
    detector's), else with the stored window (a legacy record's, or an
    operator window with no computed sibling).  The segments are cut on
    the window the record applied (:func:`~dynamat.mechanical.shpb.pipeline.effective_windows`:
    the operator's, else the computed one).

    Returns
    -------
    dict of str to tuple
        Pulse -> ``(re-detected, stored)`` for each window that differs.
        The stored window wins: it is what the archive was computed from.
        A pulse with no stored window uses the re-detected one.
    """
    applied = effective_windows(state, pulse_types)
    detected = detect_windows(state, pulse_types, missing_ok=bool(applied))
    mismatch = {}
    for pulse in pulse_types:
        reference = state.computed_windows.get(pulse) or applied.get(pulse)
        found = detected.get(pulse)
        if reference is not None and found is not None and tuple(reference) != found:
            mismatch[pulse] = (found, tuple(reference))
            logger.warning(
                "%s window re-detects as %s, stored %s — segmenting on the stored one",
                pulse, found, tuple(reference),
            )
        window = applied.get(pulse) or found
        if window is None:
            raise RuntimeError(f"no {pulse} window stored, and none detected")
        state.pulse_windows[pulse] = window
    segment_pulses(state, pulse_types)
    return mismatch


def _align(state: AnalysisState) -> None:
    """Apply the **stored** shifts and rebuild the aligned time axis.

    :meth:`PulseAligner.align` is never called here — that is the whole point
    of the module.  See the module docstring.
    """
    apply_stored_shifts(state)


def _calculate(state: AnalysisState, ontology_manager) -> dict[str, Any]:
    """Run the stress/strain calculation; the processed frame in stored units.

    :func:`dynamat.mechanical.shpb.pipeline.calculate`, which mirrors
    ``results_page._calculate_results``: existing ``processed/`` files and
    :mod:`~dynamat.mechanical.shpb.reprocess` both assume its shape.
    """
    return calculate(state, ontology_manager)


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
        The catalog query façade :func:`resolve_equipment` reads the bars,
        their materials and the gauges through; omit it and one is built
        (cheap: it parses nothing).  The specimen tree is not parsed into the
        ontology graph (it used to be: ~7.5 s per loader, and every parse
        added the tree's blank nodes again); the specimen comes from its own
        record through the instance index (:func:`load_specimen_data`).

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
        loader = TestTTLLoader(qudt_manager=getattr(ontology_manager, "qudt_manager", None),
                               ontology_graph=ontology_manager.graph)
        if not loader.load(test_ttl, state):
            result.skipped = "test TTL failed to parse"
            return result
        if state.raw_df is None:
            result.skipped = "raw signal CSV not found"
            return result
        result.raw_status = loader.raw_file_status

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
        if state.specimen_uri and not state.is_elastic:
            state.specimen_data = load_specimen_data(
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
        result.wave_speed_from_catalog = not use_recorded_wave_speed(state)

        pulses = ('incident', 'transmitted') if state.is_elastic else (
            'incident', 'transmitted', 'reflected'
        )
        result.window_mismatch = _detect_and_segment(state, pulses)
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
    csv = processed_files.csv_bytes(frame)
    result.csv_status = compare(digest_bytes(csv), recorded_checksums(csv_path, graph))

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
    csv_path.write_bytes(csv)
    result.written.append(csv_path)
    parquet = processed_files.parquet_bytes(frame)
    if parquet is not None:
        parquet_path.write_bytes(parquet)
        result.written.append(parquet_path)
    return result


def use_recorded_wave_speed(state: AnalysisState) -> bool:
    """Give the incident bar the wave speed of the record; ``False`` when it has none."""
    speed = form_number(state.equipment_form_data, 'hasPulseSpeed')
    if not speed:
        return False
    bar = state.equipment_properties['incident_bar']
    state.equipment_properties['incident_bar'] = {**bar, 'wave_speed': float(speed)}
    return True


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
