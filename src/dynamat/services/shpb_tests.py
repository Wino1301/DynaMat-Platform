"""
Headless SHPB compression tests: the wizard's rules, pipeline and writer, without Qt.

Role
----
:func:`save_shpb_test` writes one ``dyn:SHPBCompression`` test (a
specimen test, or an elastic bar-on-bar calibration test) in two stages,
so an agent or a CLI can record a test from a lab log and analyse it
later without hand-writing TTL:

**Setup** (``stage="setup"``).  The test conditions from the lab log
(bars, striker velocity and pressure, pulse shaper, momentum trap,
lubrication, date, optionally the gauges), normalised like the
equipment page's widgets and derived by the ``gui:`` rules
(:class:`~dynamat.ontology.rules.RuleEvaluator`): the five pulse
characteristics are computed (``dc:source "Computed"``), with the
uncertainties the equipment page adds
(:func:`~dynamat.mechanical.shpb.io.record_setup.compute_pulse_characteristics`).
The record is gated with the setup stage shape
(``dyn:SHPBCompressionSetupShape``: conditions complete, no analysis yet),
stamped, written and linked from the specimen.  ``dynamat --validate``
still reports it as an incomplete record until it is analysed.

**Analysis** (``stage="analysis"``).  The stored setup record (its
conditions; ``mode="edit"`` keeps its creation stamps), a raw CSV
(:class:`RawInput`: column and unit map, gauges, DAQ), and analysis
choices defaulting from the ontology (``gui:hasDefaultValue`` on the
detection, segmentation and alignment classes; the reflected pulse's
tensile polarity is a per-link default).  Then the wizard's stages on
:class:`~dynamat.mechanical.shpb.pipeline.AnalysisState`:

1. windows: detected with :class:`PulseDetector` (the computed
   windows), its parameters (k-trials, separation, metric) from the
   stored record (an edit), else the analysed records of the same session
   (same test date, bars and gauges: their modal values), else the
   ontology defaults; the operator's windows (``windows=``, or a stored
   record's) are in effect over them;
2. segmentation;
3. shifts: the seeded search (the computed shifts, recorded as a
   ``dyn:ShiftSearchActivity`` with its passes and chosen run, whose last
   box and seed replay it): the two-pass seeded ensemble
   (:func:`~dynamat.mechanical.shpb.pipeline.search_shifts`) over the
   caller's bounds, else over the box around the v2 rules' shift pair
   (:func:`~dynamat.mechanical.shpb.pipeline.toe_search_bounds`), else
   around the shift pair the bar geometry predicts
   (:func:`~dynamat.mechanical.shpb.pipeline.expected_shifts`,
   :func:`~dynamat.mechanical.shpb.core.pulse_alignment.geometric_search_bounds`;
   the automatic boxes are widened once when pass 1 sits on a bound, then
   an ask); on an edit, one seeded search replaying the stored choice
   while the caller changes none of the search inputs (box, weights,
   k-linear, first seed;
   :func:`~dynamat.mechanical.shpb.pipeline.search_mode` and
   :func:`~dynamat.mechanical.shpb.pipeline.align_shifts`, the wizard's
   rule and execution too; a replay that reproduces a stored search keeps
   its evidence), else the ensemble on the stored box; the operator's
   shifts (``shifts=``, or a stored record's) are in effect over them;
4. stress-strain and the trust card;
5. the acceptance checks (:mod:`dynamat.mechanical.shpb.checks`), with
   their JSON + 6-panel PNG written to ``report_dir``;
6. the record through
   :func:`~dynamat.mechanical.shpb.io.record_writer.write_test_bundle`,
   the writer the wizard's export calls;
7. with ``report_dir``, the run dashboard
   (:mod:`dynamat.mechanical.shpb.report`): this test's row file, then
   the directory's ``runs.csv``, ``run_data.json`` and ``index.html``
   rebuilt from every row file there (any status: saved, dry run, asked,
   failed).

``dry_run=True`` (the default) runs everything up to and including the
gate and writes nothing to the data tree; diagnostics still go to
``report_dir`` when one is given.  The service never pushes to the hub;
its caller does (the CLI leaves it to the next sync).

**Elastic tests** (``dyn:hasTestType dyn:ElasticTest``, or a
``dyn:hasTestID`` starting ``ELASTIC_SHPB_``): bar against bar, no
specimen, two pulses.  The conditions name no ``dyn:performedOn``; a
create allocates the next free ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>`` for
``dyn:hasTestDate`` under ``Config.ELASTIC_DIR``
(:func:`~dynamat.mechanical.shpb.io.record_setup.next_elastic_test_id`,
the equipment page's allocator), an edit names the record by
``dyn:hasTestID``.  The analysis detects, segments and aligns the
incident and transmitted pulses only (one shift, the transmitted one,
searched around the bar geometry's prediction), evaluates the reduced
trust card, and the writer adds the transmission bar's echo speed
(``dyn:hasEchoSpeed``, as every analysed test), the rise time and the
``dyn:GaugeCalibrationCertificate`` and, on an applied analysis write,
runs the consensus trigger (never on a dry run).

**Operator values** (2026-10-19: an operator-set value outweighs a
computed one).  For each pulse's window and detection settings, the
t = 0 threshold, the segmentation settings and the shifts the record
keeps the method's (computed) value and, when the operator's differs,
the operator's beside it (``dc:source "User"``, ``prov:wasDerivedFrom`` the
computed one; :mod:`dynamat.mechanical.shpb.io.operator_values`).  The
operator's values come from the caller (``windows=``, ``shifts=``,
``analysis=``) or, on an edit, from the stored record; a given
value equal to the computed one is stored once, as computed.  "Computed"
is today's method: the detector's windows (with the parameters in
effect), the striker's 2L/C, the ontology defaults of the other settings
(per pulse on the detection), the seeded search's shifts.  The session's
modal k-trials and separation lent to a new analysis (below) are
therefore operator values (user decision 2026-10-19), recorded beside
the computed defaults; an analysed record keeps its own detection (the
session lends to a new analysis only).

Ontology Terms
--------------
- ``dyn:SHPBCompression`` -- the test; its form fields are the conditions
- ``dyn:SpecimenTest`` / ``dyn:ElasticTest`` -- the ``dyn:hasTestType``
  values handled here
- ``dyn:performedOn`` / ``dyn:hasTestID`` -- the specimen and the ID
  derived from it (``<specimen>_SHPBTest``); an elastic test has no
  specimen and an allocated ID
- ``dyn:hasTestDate`` -- dates an elastic test's ID
- ``dyn:GaugeCalibrationCertificate`` -- what the writer adds to an
  analysed elastic test
- ``dyn:hasEchoSpeed`` -- what the writer states on the transmission bar
  of every analysed test; on a ``dyn:isEchoUnusable`` bar an elastic test
  gets its front speed (``dyn:hasMeasuredWaveSpeed``) instead
- ``dyn:isExcludedFromEchoSpeedConsensus`` /
  ``dyn:isExcludedFromRiseTimeConsensus`` /
  ``dyn:hasConsensusExclusionReason`` -- export choices; an edit keeps the
  stored ones
- ``dyn:hasPulseDuration`` / ``dyn:hasPulseLength`` / ``dyn:hasPulseSpeed``
  / ``dyn:hasPulseStrainAmplitude`` / ``dyn:hasPulseStressAmplitude`` --
  derived by ``gui:shpb_calc_001``-``005``
- ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams`` /
  ``dyn:AlignmentParams`` / ``dyn:DAQChannelConfig`` -- analysis choices
- ``dyn:hasPulseWindow`` (``dyn:PulseWindow``), the detection and
  segmentation settings, ``dyn:hasFrontThreshold`` and the shifts --
  operator value pairs, ``dc:source`` ``"Computed"`` and ``"User"``
  (the deprecated ``dyn:hasWindowSource`` of older records is read)
- ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` /
  ``dyn:hasShiftSearchRegion`` -- the requested box on
  ``dyn:AlignmentParams`` (a caller's box: ``analysis["alignment"]``
  ``{"hasTransmittedShift": {"lower_bound", "upper_bound"}}``), the
  shifts on the test; ``dyn:ShiftSearchActivity`` -- the search
  (:mod:`dynamat.mechanical.shpb.io.shift_search` reads and writes both
  schemas; the deprecated ``dyn:hasTransmittedSearchMin`` /
  ``dyn:hasAlignmentSeed`` / ``dyn:hasShiftSource`` ... of a record
  written before 2026-10-16 are read, never written)
- ``dyn:SHPBCompressionSetupShape`` -- the setup-stage gate
- ``dyn:User`` -- the class ``user`` must be an instance of

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.pipeline` -- the analysis stages
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- the writer and gate
- :mod:`dynamat.mechanical.shpb.io.record_setup` -- test ID, pulse
  characteristics, the computed stamp
- :mod:`dynamat.mechanical.shpb.checks` -- acceptance checks, diagnostics
- :mod:`dynamat.mechanical.shpb.report` -- the run dashboard of a report
  directory
- :mod:`dynamat.services._form_values` -- value normalisation and rule
  derivation shared with :mod:`dynamat.services.specimens`
- :mod:`dynamat.services.cli` -- ``dynamat shpb setup | analyze``

Notes
-----
**Values in.**  ``conditions`` keys and value shapes are those of
:func:`dynamat.services.save_specimen` (full URIs, ``dyn:`` CURIEs or
bare local names; a measurement as a number in the property's
``dyn:hasUnit`` or ``{"value", "unit", "uncertainty"}``).
``dyn:performedOn`` names the specimen (a URI, a CURIE or the specimen
ID, ``DYNML-SS316-0040``).  The strain gauges may be given as
``dyn:hasIncidentStrainGauge`` / ``dyn:hasTransmissionStrainGauge`` or
in :class:`RawInput`.

**Never from the caller.**  Provenance stamps; ``dyn:hasUser`` (it is
``user`` on a create and the stored operator on an edit, where ``user``
becomes the analyst of the analysis run; a different one is an error);
``dyn:hasTestID`` on a create
(derived from the specimen, or allocated for an elastic test; a
different one is an error); the five pulse characteristics (derived; a
supplied value that disagrees with the rules is an error, judged by the
save gate's own comparison); the analysis outputs (window indices, shift
values, front index: pass ``windows=`` / ``shifts=`` instead: the
operator's values, recorded beside the computed ones).

**Automatic detection.**  The detection parameters start at the
ontology defaults, the wizard's starting values that an operator tunes
per record, over which lie the modal k-trials, separation and metric of
the analysed records of the same session (same test date, incident /
transmission bars and gauges; ``SHPBSaveResult.detection_source``), and
on an edit of an analysed record its stored ones (see Edit).  On the 95
operator-revised analyses (2026-10-15, pulse points from the logged
striker) the session's modal parameters found the operator's pulse on
96 % of pulses (all three on 80 of 91 records), the defaults on 79 %
(50 of 95); bounding the detector to the pulse-anchored windows was
worse (72-75 %), so it is a check (10) instead.  A misdetected window
shows in checks 1 (replay), 3 (lag) and 10 (anchored).  Per-pulse choices (``analysis={"reflected": {"hasKTrials":
"1500,1000,500"}}``) or ``windows=`` correct it.

**Edit.**  ``mode="edit"`` starts from the stored record's conditions
(the computed pulse values re-derived), lays the supplied ones over
them, and keeps the stored creation stamps.  A setup-stage edit of an
analysed record is refused (it would drop the analysis).  An
analysis-stage edit of an analysed record also starts from its stored
**analysis choices**: each pulse's detection parameters (pulse points,
k-trials, polarity, bounds, separation, metric), the segmentation
(points, threshold, sign tolerance) and the alignment inputs (requested
search box and its region, weights, k-linear, front threshold, and the
stored search's first seed), as ontology defaults <- stored <-
``analysis=``.  So a re-analysis re-runs the operator's
detection and seeded search unless told otherwise.  A fitness weight the
stored record does not carry is the value it had when the record was
aligned (``dyn:hasToeWeight`` / ``dyn:hasTimingWeight`` did not exist
before 2026-10-15: 0; FBC / CCC / SRCV / NRMSE 0.35 / 0.25 / 0.25 / 0.15),
never the current default, so a re-analysis of an operator's record
scores with the fitness it was aligned with.  ``realign=True`` is the
explicit opt-in to the current method: the stored alignment inputs are
dropped, so the weights, search region and seed are those of a new
analysis (the computed shifts are searched anew); the stored detection
and every stored operator value are kept (pass ``analysis=`` or
``windows=`` to change them).  ``drop_overrides=True`` discards the
stored operator values (windows, detection and segmentation settings,
threshold, shifts): the computed values alone are then in effect and
stored.  Computed outputs are never carried (the computed windows and
shifts are recomputed, the front index too); the stored record's
operator values are (each stays in effect over the recomputed value; a
legacy record's unsourced window / shift / plain setting is the
operator's, and is stored as computed when it equals the recomputed
value).  The stored applied shift pair and the stored choice's seed are
reported as ``SHPBSaveResult.stored_shifts`` / ``stored_seed``.  The
striker's pulse points (``2L/C``, the computed value) apply where
neither the stored record nor the caller set an operator value.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdflib import Graph, URIRef
from rdflib.namespace import RDF

from dynamat.config import config
from dynamat.ontology.provenance import STAMP_PREDICATES, MissingUserError
from dynamat.ontology.rules.rule_evaluator import record_values
from dynamat.ontology.types import COMPUTED_SOURCE, USER_SOURCE
from dynamat.services._form_values import DYN, FormValues, as_bool, curie, evaluator_for

if TYPE_CHECKING:
    from dynamat.mechanical.shpb.checks import CheckReport
    from dynamat.mechanical.shpb.io.shift_search import ShiftSearch
    from dynamat.mechanical.shpb.io.record_writer import RecordWriteResult
    from dynamat.mechanical.shpb.pipeline import AnalysisState
    from dynamat.ontology.manager import OntologyManager
    from dynamat.ontology.validation import ValidationResult

logger = logging.getLogger(__name__)

SHPB_CLASS = DYN + "SHPBCompression"
HAS_TEST_ID = DYN + "hasTestID"
PERFORMED_ON = DYN + "performedOn"
HAS_TEST_TYPE = DYN + "hasTestType"
HAS_TEST_DATE = DYN + "hasTestDate"
HAS_USER = DYN + "hasUser"
SPECIMEN_TEST = DYN + "SpecimenTest"
ELASTIC_TEST = DYN + "ElasticTest"
INCIDENT_GAUGE = DYN + "hasIncidentStrainGauge"
TRANSMISSION_GAUGE = DYN + "hasTransmissionStrainGauge"
_USER_CLASS = URIRef(DYN + "User")

_DETECTION_CLASS = DYN + "PulseDetectionParams"
_SEGMENTATION_CLASS = DYN + "SegmentationParams"
_ALIGNMENT_CLASS = DYN + "AlignmentParams"
_DAQ_CLASS = DYN + "DAQChannelConfig"

#: Keys of ``analysis=``: the sub-record each one fills.
ANALYSIS_KEYS: tuple[str, ...] = (
    "detection", "incident", "transmitted", "reflected", "segmentation", "alignment", "export",
)

#: Links the record carries only once it is analysed (a setup edit refuses them).
_ANALYSED_LINKS = (DYN + "hasAlignmentParams", DYN + "hasDataSeries", DYN + "hasScienceTrustCard")

#: Analysis outputs an edit never carries from the stored record into the new
#: analysis's choices (windows and their source, the segment length the
#: alignment page copies).  The alignment's box, region, results and search
#: are read through :mod:`dynamat.mechanical.shpb.io.shift_search`.
_OUTPUT_FIELDS = frozenset(DYN + p for p in (
    "hasStartIndex", "hasEndIndex", "hasWindowLength", "hasWindowSource", "hasPulseWindow",
    "hasCenteredSegmentPoints",
))
#: The settings kept as operator value pairs: read with io.operator_values, never as plain fields.
#: (Its SETTINGS, named here because that module is imported lazily; a test pins the two equal.)
_PAIR_SETTINGS = frozenset(DYN + p for p in (
    "hasPulsePoints", "hasKTrials", "hasMinSeparation", "hasDetectionLowerBound",
    "hasDetectionUpperBound", "hasFrontThreshold", "hasSegmentPoints",
    "hasSegmentThreshold", "hasSegmentSignTolerance",
))
#: Deprecated alignment inputs a caller may still name: the error points to the replacement.
_LEGACY_BOX_KEYS = frozenset(DYN + p for p in (
    "hasTransmittedSearchMin", "hasTransmittedSearchMax", "hasReflectedSearchMin", "hasReflectedSearchMax",
))
#: The export choices, booleans and reasons: the assessment override and the
#: consensus exclusions (io.ttl_loader.CONSENSUS_EXCLUSION_FIELDS).
_EXPORT_FLAGS = (DYN + "isAssessmentOverridden", DYN + "isExcludedFromEchoSpeedConsensus",
                 DYN + "isExcludedFromRiseTimeConsensus")
_EXPORT_REASONS = (DYN + "hasOverrideReason", DYN + "hasConsensusExclusionReason")
#: The detection parameters taken from the session's records (their modal values).
_SESSION_DETECTION = frozenset(DYN + p for p in ("hasKTrials", "hasMinSeparation", "hasSelectionMetric"))

# DAQ form property -> the key the raw-data page stores in state.daq_config.
_DAQ_KEYS = {"hasADCFullScale": "adc_full_scale", "hasADCBits": "adc_bits",
             "hasTriggerThreshold": "trigger_threshold"}

Stage = Literal["setup", "analysis"]
Mode = Literal["create", "edit"]


@dataclass(frozen=True)
class RawInput:
    """
    The raw signal of an analysis-stage save.

    Attributes
    ----------
    csv : pathlib.Path
        Raw CSV (header row; one time and two gauge columns, optionally
        a laser gate column).
    columns : mapping of str to str
        ``time`` / ``incident`` / ``transmitted`` (and the optional
        ``laser``) -> column name; a channel left out is found by its
        canonical name (case ignored), an optional one neither named nor
        found is not stored.
    units : mapping of str to str
        Channel -> unit the column was recorded in (``unit:MicroSEC``,
        ``unit:MilliV``, ...); default: the raw series unit (ms, V).
    gauges : mapping of str to str
        ``incident`` / ``transmitted`` -> ``dyn:StrainGauge``; default:
        the gauges in the conditions or the stored record.
    daq : mapping of str to mapping
        Channel -> ``dyn:DAQChannelConfig`` values (``hasADCFullScale``,
        ``hasADCBits``, ``hasTriggerThreshold``); fields left out take
        their ontology default (10 V, 16 bit, -300 mV).
    """

    csv: Path
    columns: Mapping[str, str] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)
    gauges: Mapping[str, str] = field(default_factory=dict)
    daq: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class SHPBSaveResult:
    """
    Outcome of one :func:`save_shpb_test` call.

    Attributes
    ----------
    test_id : str or None
        ``<specimen>_SHPBTest``, or an elastic test's
        ``ELASTIC_SHPB_<YYYYMMDD>_<NNNN>``; ``None`` when neither could
        be worked out.
    specimen_id : str or None
        ``None`` for an elastic test.
    stage : {"setup", "analysis"}
    mode : {"create", "edit"}
    dry_run : bool
    written : bool
        ``True`` when the record was written (never on a dry run).
    ttl_path : pathlib.Path or None
        The test TTL written (or that would be).
    values : dict of str to Any
        The test's conditions as written (equipment form data).
    derived : dict of str to Any
        The subset the service derived (pulse characteristics, test ID,
        test type).
    is_elastic : bool
        An elastic (bar-on-bar) test.
    windows : dict of str to (int, int)
        Pulse windows (analysis): three, or two on an elastic test.
    window_source, shift_source : str or None
        ``"User"`` (an operator's value in effect: any window; every
        shift) or ``"Computed"`` (detected / searched).
    window_sources : dict of str to str
        Per pulse, ``"User"`` or ``"Computed"``: whose window is in effect.
    computed_windows : dict of str to (int, int)
        The detector's windows (recorded beside the operator's).
    shifts : tuple of (int, int) or None
        ``(transmitted, reflected)`` shift pair applied (reflected ``0``
        on an elastic test): the operator's where set, else the computed.
    computed_shifts : tuple of (int, int) or None
        The search's pair (``None``: no computed shifts, the operator's
        alone).
    expected_shifts : tuple of (float, float) or None
        The geometric shift pair (the centre of the automatic search).
    search_bounds : tuple of ((int, int), (int, int)) or None
        The search region used.
    seed : int or None
        The chosen run's seed (``dyn:hasSeed`` on the record's
        ``dyn:ShiftSearchRun``; with ``search_bounds``, its pass's box, one
        seeded search replays the shifts); the first seed when nothing
        was searched.
    search_region : str or None
        Where the search box came from: ``"given"`` (the caller's
        bounds), ``"stored"`` (the record's: one seeded search, the
        replay), ``"toe"`` (around the v2 rules' shift pair,
        ``search_centre``), ``"geometric"`` (around the geometric shift
        pair).
    search_centre : tuple of (int, int) or None
        The v2 pair the ``"toe"`` box is centred on.
    response_end : int or None
        The operator's end of the response in effect
        (``dyn:hasResponseEndIndex``, an exclusive index on the aligned
        segment; ``None``: the whole segment): given
        (``analysis["alignment"]``) or carried from the stored record.
        The trust card, the checks, the summary and the curves read the
        response up to it; the processed series keep the whole segment.
    detection_source : dict of str to str
        Per pulse, where the detection parameters came from: ``"given"``,
        ``"stored"``, ``"session (N)"`` (the modal values of N analysed
        records of the same session) or ``"default"``.
    alignment_search : dict or None
        The search, JSON-ready
        (:meth:`~dynamat.mechanical.shpb.core.pulse_alignment.EnsembleAlignment.to_dict`):
        each pass's box, seeds, members, median and spread (the shift
        uncertainty), widening and asks.
    ensemble_spread : tuple of (float, float) or None
        Pass 2's ``(std T, std R)`` in samples
        (:attr:`~dynamat.mechanical.shpb.core.pulse_alignment.SearchPass.spread`);
        ``None`` when no pass 2 ran (shifts set by hand, a replay, an ask).
        Reported only, never stored on the record.
    member_agreement : tuple of (int, int) or None
        ``(agreeing, members)`` of pass 2: the members within
        ``MEMBER_AGREEMENT_SAMPLES`` (20) of the chosen pair
        (:meth:`~dynamat.mechanical.shpb.core.pulse_alignment.SearchPass.agreement`);
        ``None`` as for *ensemble_spread*.  Reported only.
    stored_shifts : tuple of (int, int) or None
        An analysis edit: the shift pair the stored record applied.
    stored_seed : int or None
        An analysis edit: the stored choice's seed (``None``: none stored).
    shift_search : dict or None
        The alignment as the record stores it
        (:meth:`~dynamat.mechanical.shpb.io.shift_search.ShiftSearch.to_dict`:
        shifts and their sources, front index, method, passes, chosen
        seed and fitness).
    checks : CheckReport or None
        The acceptance checks (analysis).
    diagnostics : dict of str to pathlib.Path
        Written to the report directory: ``json`` / ``png`` (the checks),
        ``row`` (this test's dashboard row), ``csv`` / ``data`` /
        ``index`` (the directory's ``runs.csv``, ``run_data.json`` and
        ``index.html``).
    gate : ValidationResult or None
        The save gate's findings; ``None`` when an error stopped the save
        before the gate.
    record : RecordWriteResult or None
        The writer's result.
    errors, warnings : tuple of str
    summary : dict or None
        The analysis as the run dashboard reads it
        (:func:`~dynamat.mechanical.shpb.report.analysis_summary`): bars,
        striker, strain gauges, material, amplitude ratios, E, yield,
        peak stress, max strain, plateau strain rate, the stress-strain
        curves downsampled.  Reported only.
    elapsed_s : float or None
        Wall time of the call (seconds), without the dashboard rebuild.
    """

    test_id: str | None
    specimen_id: str | None
    stage: Stage
    mode: Mode
    dry_run: bool
    is_elastic: bool = False
    written: bool = False
    ttl_path: Path | None = None
    values: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)
    windows: dict[str, tuple[int, int]] = field(default_factory=dict)
    window_source: str | None = None
    window_sources: dict[str, str] = field(default_factory=dict)
    computed_windows: dict[str, tuple[int, int]] = field(default_factory=dict)
    shifts: tuple[int, int] | None = None
    shift_source: str | None = None
    computed_shifts: tuple[int, int] | None = None
    expected_shifts: tuple[float, float] | None = None
    search_bounds: tuple[tuple[int, int], tuple[int, int]] | None = None
    seed: int | None = None
    search_region: str | None = None
    search_centre: tuple[int, int] | None = None
    response_end: int | None = None
    detection_source: dict[str, str] = field(default_factory=dict)
    alignment_search: dict[str, Any] | None = None
    ensemble_spread: tuple[float, float] | None = None
    member_agreement: tuple[int, int] | None = None
    stored_shifts: tuple[int, int] | None = None
    stored_seed: int | None = None
    shift_search: dict[str, Any] | None = None
    checks: CheckReport | None = None
    diagnostics: dict[str, Path] = field(default_factory=dict)
    gate: ValidationResult | None = None
    record: RecordWriteResult | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    summary: dict[str, Any] | None = None
    elapsed_s: float | None = None

    @property
    def ok(self) -> bool:
        """``True`` when there are no errors and the gate passed."""
        return not self.errors and self.gate is not None and bool(self.gate.conforms)

    @property
    def gate_violations(self) -> list[Any]:
        """The gate's blocking issues (empty without a gate report)."""
        return list(self.gate.violations) if self.gate is not None else []


# ============================================================================
# Public API
# ============================================================================

def save_shpb_test(
    conditions: Mapping[str, Any],
    user: str,
    *,
    stage: Stage = "setup",
    raw: RawInput | None = None,
    analysis: Mapping[str, Mapping[str, Any]] | None = None,
    windows: Mapping[str, tuple[int, int]] | None = None,
    shifts: tuple[int, int] | None = None,
    seed: int | None = None,
    mode: Mode = "create",
    dry_run: bool = True,
    report_dir: Path | str | None = None,
    run_search_checks: bool = True,
    realign: bool = False,
    drop_overrides: bool = False,
    ontology_manager: OntologyManager | None = None,
) -> SHPBSaveResult:
    """
    Write (or dry-run) one SHPB test, setup or analysis stage.

    Parameters
    ----------
    conditions : mapping of str to Any
        Test conditions (equipment form fields; see the module Notes).
        A specimen test needs ``dyn:performedOn``.  An elastic test
        gives ``dyn:hasTestType dyn:ElasticTest`` and no specimen; a
        create needs ``dyn:hasTestDate`` (it dates the allocated ID), an
        edit ``dyn:hasTestID``.  With ``mode="edit"`` the conditions may
        hold only the record's identity (``dyn:performedOn``, or an
        elastic test's ``dyn:hasTestID``): the stored conditions are
        used, the supplied ones laid over them.
    user : str
        URI (full or ``dyn:`` CURIE) of the ``dyn:User`` saving: the
        provenance stamps, ``dyn:hasUser`` of the analysis run, and
        ``dyn:hasUser`` of a new test (an edit keeps the stored
        operator).  Required.
    stage : {"setup", "analysis"}, optional
        See the module docstring.
    raw : RawInput or None, optional
        The raw signal; required at the analysis stage.
    analysis : mapping or None, optional
        Analysis choices over the ontology defaults: ``"detection"``
        (every pulse), ``"incident"`` / ``"transmitted"`` /
        ``"reflected"`` (one pulse), ``"segmentation"``,
        ``"alignment"`` (weights, k-linear, front threshold, search
        bounds), ``"export"`` (``isAssessmentOverridden``,
        ``hasOverrideReason``, and the consensus exclusions
        ``isExcludedFromEchoSpeedConsensus``,
        ``isExcludedFromRiseTimeConsensus``,
        ``hasConsensusExclusionReason``: an edit keeps the stored ones
        unless given); each a mapping of that class's fields.
    windows : mapping or None, optional
        ``pulse -> (start, end)`` raw indices for every pulse of the
        test (three; ``incident`` and ``transmitted`` on an elastic
        test): the operator's windows, in effect over the detected ones
        (each stored ``"User"`` beside the computed window when it
        differs); ``None`` keeps a stored record's operator windows.
    shifts : tuple of int or None, optional
        ``(transmitted, reflected)``: the operator's shifts (an elastic
        test: ``(transmitted,)``), in effect over the searched ones (the
        search still runs; each stored ``"User"`` beside the computed
        shift when it differs); ``None`` keeps a stored record's.
    seed : int or None, optional
        The search's first seed; ``None`` takes the stored search's (an
        edit), else :data:`~dynamat.mechanical.shpb.core.pulse_alignment.DEFAULT_SEARCH_SEED`.
    mode : {"create", "edit"}, optional
        ``"create"`` (default): no test record may exist yet.
        ``"edit"``: rewrite the existing one, keeping its creation stamps.
    dry_run : bool, optional
        ``True`` (default): write nothing to the data tree.
    report_dir : path-like or None, optional
        Where the acceptance checks' JSON + PNG go (analysis stage), and
        the run dashboard: this test's row file, the directory's
        ``runs.csv``, ``run_data.json`` and ``index.html`` rebuilt
        (:func:`~dynamat.mechanical.shpb.report.update_dashboard`).
    run_search_checks : bool, optional
        Run the shift replay of check 1 (one seeded search on the stored
        box and seed) and the score map: the slow part of the checks.
    realign : bool, optional
        An analysis edit of an analysed record: align with the current
        method instead of the stored alignment inputs (kept: the t = 0
        threshold, the detection).  ``False`` (default) replays the
        stored inputs; see the module Notes (Edit).  Either way the
        stored operator values stay in effect.
    drop_overrides : bool, optional
        An analysis edit: discard the stored operator values (windows,
        detection and segmentation settings, threshold, shifts), so the
        computed values alone are in effect and stored.  Given values
        (``windows=`` / ``shifts=`` / ``analysis=``) still apply.
    ontology_manager : OntologyManager or None, optional
        Loaded ontology; ``None`` loads one (once per process).

    Returns
    -------
    SHPBSaveResult
        Never raises for bad input: problems are in ``errors``.

    Raises
    ------
    ValueError
        *stage* or *mode* is not one of its values (a programming error).
    """
    if stage not in ("setup", "analysis"):
        raise ValueError(f"stage must be 'setup' or 'analysis', not {stage!r}")
    if mode not in ("create", "edit"):
        raise ValueError(f"mode must be 'create' or 'edit', not {mode!r}")
    from dynamat.services.specimens import _ontology_manager

    started = time.perf_counter()
    om = _ontology_manager(ontology_manager)
    save = _SHPBSave(om, stage, mode, dry_run)
    report_path = Path(report_dir) if report_dir else None
    result = save.run(
        conditions, user, raw=raw, analysis=analysis or {}, windows=windows, shifts=shifts,
        seed=seed, report_dir=report_path, run_search_checks=run_search_checks, realign=realign,
        drop_overrides=drop_overrides,
    )
    result = replace(result, elapsed_s=time.perf_counter() - started)
    if report_path is not None and stage == "analysis":
        result = _dashboard(result, report_path)
    return result


def _dashboard(result: SHPBSaveResult, report_dir: Path) -> SHPBSaveResult:
    """*result* with its dashboard row written and the directory's page rebuilt (informs, never blocks)."""
    from dynamat.mechanical.shpb.report import update_dashboard

    try:
        paths = update_dashboard(result, report_dir)
    except Exception as exc:  # the dashboard informs; its failure never changes the save
        logger.warning("Run dashboard not updated in %s: %s", report_dir, exc, exc_info=True)
        return replace(result, warnings=(*result.warnings, f"Run dashboard not updated: {exc}"))
    return replace(result, diagnostics={**result.diagnostics, **paths})


# ============================================================================
# The save
# ============================================================================

class _SHPBSave:
    """One :func:`save_shpb_test` call: accumulates errors and warnings."""

    def __init__(self, om: OntologyManager, stage: Stage, mode: Mode, dry_run: bool) -> None:
        self.om = om
        self.stage = stage
        self.mode = mode
        self.dry_run = dry_run
        self.evaluator = evaluator_for(om)
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.form = self._form(SHPB_CLASS, "SHPB test")
        self.out: dict[str, Any] = {}      # result fields gathered on the way
        self.test_id: str | None = None
        self.specimen_id: str | None = None
        self.is_elastic = False
        self.ttl: Path | None = None
        self._loader: Any = None
        self._stored: tuple[Graph, URIRef] | None = None   # an edit's stored record and node

    def _form(self, class_uri: str, label: str, *, keep_zeros: bool = False) -> FormValues:
        from dynamat.mechanical.shpb.io.operator_values import ZERO_SETTINGS

        return FormValues(self.om, self.evaluator, class_uri, label=label,
                          errors=self.errors, warnings=self.warnings, keep_zeros=keep_zeros,
                          zero_measurements=ZERO_SETTINGS)

    # -- entry -----------------------------------------------------------

    def run(self, conditions: Mapping[str, Any], user: str, **kwargs: Any) -> SHPBSaveResult:
        user_uri = self._user(user)
        specimen_uri = self._identity(conditions)
        if self.errors:
            return self._result()
        stored = self._stored_conditions()
        if self.errors:
            return self._result()
        state = self._state(specimen_uri)
        form_data = self._conditions(stored, conditions, user_uri, state)
        if self.errors:
            return self._result(values=form_data)
        if self.stage == "setup":
            return self._write(state, form_data, user_uri)
        return self._analyse(state, form_data, user_uri, **kwargs)

    # -- who and what ----------------------------------------------------

    def _user(self, user: str) -> str | None:
        if not user or not str(user).strip():
            self.errors.append(str(MissingUserError(
                "No user: every saved record names who created it (dyn:hasCreatedBy) "
                "and who last modified it (dyn:hasModifiedBy); pass the dyn:User URI.")))
            return None
        uri = self.form.uri(str(user).strip())
        if (URIRef(uri), RDF.type, _USER_CLASS) not in self.om.graph:
            self.errors.append(f"{curie(uri)} is not a known dyn:User")
        return uri

    def _identity(self, conditions: Mapping[str, Any]) -> str | None:
        """Specimen or elastic test; sets the test ID and TTL path, returns the specimen URI."""
        from dynamat.mechanical.shpb.io.record_setup import ELASTIC_TEST_PREFIX

        supplied = {self.form.uri(str(k).strip()): v for k, v in conditions.items()}
        given_type = supplied.get(HAS_TEST_TYPE)
        type_uri = self.form.uri(str(given_type).strip()) if given_type not in (None, "") else None
        given_id = str(supplied.get(HAS_TEST_ID) or "").strip()
        self.is_elastic = type_uri == ELASTIC_TEST or given_id.startswith(ELASTIC_TEST_PREFIX)
        if self.is_elastic:
            self._elastic_identity(supplied, type_uri, given_id)
            return None
        return self._specimen(supplied)

    def _elastic_identity(self, supplied: dict[str, Any], type_uri: str | None, given_id: str) -> None:
        """An elastic test's ID (allocated on create, given on edit) and TTL path."""
        from dynamat.mechanical.shpb.io.record_setup import ELASTIC_TEST_PREFIX, next_elastic_test_id

        if type_uri not in (None, ELASTIC_TEST):
            self.errors.append(f"{given_id} is an elastic test ID; dyn:hasTestType {curie(type_uri)} "
                               f"is not dyn:ElasticTest")
        if str(supplied.get(PERFORMED_ON) or "").strip():
            self.errors.append("An elastic (bar-on-bar) test has no specimen: leave dyn:performedOn out")
        if self.mode == "create":
            stamp = _id_date(supplied.get(HAS_TEST_DATE))
            if stamp is None:
                self.errors.append("An elastic test's ID is dated: dyn:hasTestDate (YYYY-MM-DD) is required")
                return
            self.test_id = next_elastic_test_id(stamp, config.ELASTIC_DIR)
        elif not given_id.startswith(ELASTIC_TEST_PREFIX):
            self.errors.append(f"An elastic test edit names its record: dyn:hasTestID "
                               f"({ELASTIC_TEST_PREFIX}<YYYYMMDD>_<NNNN>)")
            return
        else:
            self.test_id = given_id
        self.ttl = config.ELASTIC_DIR / self.test_id / f"{self.test_id}.ttl"

    def _specimen(self, supplied: dict[str, Any]) -> str | None:
        """The specimen URI from ``dyn:performedOn``; sets the test ID and TTL path."""
        raw = supplied.get(PERFORMED_ON)
        if raw is None or not str(raw).strip():
            self.errors.append("dyn:performedOn (the specimen tested) is required "
                               "(an elastic bar-on-bar test: dyn:hasTestType dyn:ElasticTest)")
            return None
        text = str(raw).strip()
        uri = self.form.uri(text if ":" in text else text.replace("-", "_"))
        local = uri.rsplit("#", 1)[-1]
        from dynamat.mechanical.shpb.io.record_setup import specimen_test_id

        self.specimen_id = local.replace("_", "-")
        self.test_id = specimen_test_id(self.specimen_id)
        folder = config.resolve_specimen_dir(self.specimen_id)
        if not (folder / f"{self.specimen_id}_specimen.ttl").exists():
            self.errors.append(f"No specimen record for {self.specimen_id}: {folder}")
            return uri
        self.ttl = folder / f"{self.test_id}.ttl"
        return uri

    def _stored_conditions(self) -> dict[str, Any]:
        """The stored record's form-field values (edit), checked against the mode and stage."""
        exists = self.ttl is not None and self.ttl.exists()
        if self.mode == "create":
            if exists:
                self.errors.append(
                    f"{self.test_id} already exists ({self.ttl}); save with mode='edit' "
                    f"(CLI: an existing record is edited)")
            return {}
        if not exists:
            self.errors.append(f"No test record to edit: {self.ttl}")
            return {}
        graph = Graph()
        try:
            graph.parse(self.ttl, format="turtle")
        except Exception as exc:  # any parser failure: the record cannot be edited
            self.errors.append(f"{self.ttl} cannot be read: {exc}")
            return {}
        node = URIRef(DYN + self.test_id)
        if (node, RDF.type, URIRef(SHPB_CLASS)) not in graph:
            self.errors.append(f"{self.ttl} holds no dyn:SHPBCompression {self.test_id}")
            return {}
        if self.is_elastic and (node, URIRef(HAS_TEST_TYPE), URIRef(ELASTIC_TEST)) not in graph:
            self.errors.append(f"{self.test_id} is not recorded as a dyn:ElasticTest")
            return {}
        if self.stage == "setup" and any((node, URIRef(p), None) in graph for p in _ANALYSED_LINKS):
            self.errors.append(
                f"{self.test_id} is analysed; a setup-stage edit would drop its analysis "
                f"(edit it at the analysis stage)")
            return {}
        self._stored = (graph, node)
        values = record_values(graph, node, self.om.graph)
        return {prop: value for prop, value in values.items() if prop in self.form.fields}

    def _state(self, specimen_uri: str | None) -> AnalysisState:
        from dynamat.mechanical.shpb.pipeline import AnalysisState

        return AnalysisState(test_id=self.test_id, specimen_id=self.specimen_id,
                             specimen_uri=specimen_uri, is_elastic=self.is_elastic)

    # -- conditions ------------------------------------------------------

    def _conditions(
        self, stored: dict[str, Any], supplied: Mapping[str, Any], user: str | None,
        state: AnalysisState,
    ) -> dict[str, Any]:
        """The equipment form data: stored <- supplied, normalised, derived, stamped."""
        from dynamat.mechanical.shpb.io.record_setup import (
            COMPUTED_PULSE_PROPERTIES, TEST_PLACEHOLDER, apply_pulse_uncertainties,
            compute_pulse_characteristics, shpb_test_type, stamp_computed_pulse_values,
        )

        computed = {DYN + local for local in COMPUTED_PULSE_PROPERTIES}
        supplied_full = {self.form.uri(str(k).strip()): v for k, v in supplied.items()}
        self._check_identity(supplied_full, user)
        base = {p: v for p, v in stored.items()
                if p not in computed and p not in (HAS_USER, HAS_TEST_ID, PERFORMED_ON)
                and p not in STAMP_PREDICATES}
        readonly = self._not_entered()
        for prop in list(supplied_full):
            if prop in readonly:
                self.errors.append(f"{curie(prop)} is written by the analysis, not entered")
                supplied_full.pop(prop)
        for prop in (HAS_USER, HAS_TEST_ID, PERFORMED_ON):
            supplied_full.pop(prop, None)
        values = self.form.normalise({**base, **supplied_full})
        test_type = values.get(HAS_TEST_TYPE)
        expected_type = shpb_test_type(self.is_elastic)   # the wizard's rule too
        if test_type is None:
            values[HAS_TEST_TYPE] = expected_type
        elif test_type != expected_type:
            self.errors.append(f"dyn:hasTestType {curie(test_type)}: the headless service handles "
                               f"dyn:SpecimenTest and dyn:ElasticTest")
        if self.errors:
            return values

        outcome = self.form.evaluate(values)
        final, derived = self.form.derive(values, outcome, self.test_id or "new SHPB test")
        final[HAS_TEST_ID] = self.test_id
        if not self.is_elastic:
            final[PERFORMED_ON] = state.specimen_uri
        derived[HAS_TEST_ID] = self.test_id
        if test_type is None:
            derived[HAS_TEST_TYPE] = expected_type
        state.gauge_mapping = {
            "incident": final.pop(INCIDENT_GAUGE, None),
            "transmitted": final.pop(TRANSMISSION_GAUGE, None),
        }
        state.equipment_form_data = final
        if self.errors:
            return final

        state.equipment_properties = self._equipment(state)
        if state.equipment_properties is not None:
            chars = compute_pulse_characteristics(
                state.equipment_properties, final, state.sampling_interval, self.om)
            if chars is not None:
                apply_pulse_uncertainties(final, chars)
                state.pulse_characteristics = chars
        stamp_computed_pulse_values(final, DYN + TEST_PLACEHOLDER)
        self.out["derived"] = {p: final[p] for p in derived if p in final}
        return final

    def _check_identity(self, supplied: dict[str, Any], user: str | None) -> None:
        """``dyn:hasUser`` / ``dyn:hasTestID`` may be given only as what the service sets."""
        given_user = supplied.get(HAS_USER)
        if given_user:
            users = given_user if isinstance(given_user, (list, tuple)) else [given_user]
            stored = set(map(str, self._stored[0].objects(self._stored[1], URIRef(HAS_USER)))) if self._stored else set()
            operators = stored or {user or ""}
            if {self.form.uri(str(u)) for u in users} != operators:
                whose = "the stored operator" if stored else "the saving user"
                self.errors.append(f"dyn:hasUser is {whose} ({', '.join(map(curie, sorted(operators)))}), "
                                   f"not {', '.join(map(str, users))}")
        given_id = supplied.get(HAS_TEST_ID)
        if given_id and str(given_id).strip() != self.test_id:
            origin = "allocated for the test date" if self.is_elastic else "derived from the specimen"
            self.errors.append(f"dyn:hasTestID is {origin} ({self.test_id}), not {given_id}")

    def _not_entered(self) -> set[str]:
        """Read-only form fields no rule derives (``dyn:hasMeasuredWaveSpeed``, the analysis writes it)."""
        rules = self.evaluator.constraints_for_class(SHPB_CLASS)
        targets = {r.calculation_target for r in rules if r.calculation_target}
        return {p for p, meta in self.form.fields.items() if meta.is_read_only and p not in targets}

    def _equipment(self, state: AnalysisState) -> dict[str, Any] | None:
        from dynamat.mechanical.shpb.io import resolve_equipment
        from dynamat.mechanical.shpb.io.specimen_loader import SpecimenLoader

        # Catalog reads only (bars, their materials, gauges), which the
        # ontology graph holds: the specimen tree is never parsed into it.
        # The specimen comes from its own record (the instance index in
        # pipeline.load_specimen_data; its type for the gate in
        # record_writer._gate_type_source).
        if self._loader is None:
            self._loader = SpecimenLoader(self.om)
        equipment = resolve_equipment(
            equipment_form_data=state.equipment_form_data,
            gauge_mapping={k: v for k, v in state.gauge_mapping.items() if v},
            specimen_loader=self._loader,
        )
        if equipment is None:
            self.warnings.append("The bars could not be resolved from the catalog; "
                                 "pulse characteristics carry the rules' uncertainties only")
        return equipment

    # -- analysis --------------------------------------------------------

    def _analyse(
        self, state: AnalysisState, form_data: dict[str, Any], user: str | None, *,
        raw: RawInput | None, analysis: Mapping[str, Mapping[str, Any]],
        windows: Mapping[str, tuple[int, int]] | None, shifts: tuple[int, int] | None,
        seed: int | None, report_dir: Path | None, run_search_checks: bool, realign: bool,
        drop_overrides: bool = False,
    ) -> SHPBSaveResult:
        from dynamat.mechanical.shpb import pipeline as P

        if raw is None:
            self.errors.append("The analysis stage needs the raw signal (raw=RawInput(csv=...))")
            return self._result(values=form_data)
        unknown = set(analysis) - set(ANALYSIS_KEYS)
        if unknown:
            self.errors.append(f"Unknown analysis keys {sorted(unknown)}; expected {list(ANALYSIS_KEYS)}")
        if self.is_elastic and "reflected" in analysis:
            self.errors.append("An elastic test has no reflected pulse (analysis key 'reflected')")
        if not self.is_elastic:
            state.specimen_data = P.load_specimen_data(state.specimen_uri, self.om)
            if not state.specimen_data:
                self.errors.append(f"Specimen {self.specimen_id} has no readable record")
        try:
            P.load_raw_csv(state, raw.csv, self.om, column_mapping=dict(raw.columns),
                           unit_mapping=dict(raw.units))
        except (OSError, ValueError, KeyError) as exc:
            self.errors.append(f"Raw CSV {raw.csv}: {exc}")
        if not state.sampling_interval:
            self.errors.append("The sampling interval cannot be measured off the time column")
        self._gauges(state, raw)
        state.daq_config = self._daq(raw)
        choices = self._choices(analysis, realign, self._session_records(state), drop_overrides=drop_overrides)
        stored = self._stored_search()
        self.out["stored_shifts"] = stored.applied if stored is not None else None
        self.out["stored_seed"] = stored.seed if stored is not None else None
        if self.errors:
            return self._result(values=form_data)

        # Equipment (with the gauges) and the pulse characteristics, as the
        # equipment page computes them once the raw data is loaded.
        from dynamat.mechanical.shpb.io.record_setup import (
            apply_pulse_uncertainties, compute_pulse_characteristics,
        )

        state.equipment_properties = self._equipment(state)
        if state.equipment_properties is None:
            self.errors.append("The equipment cannot be resolved (bars, gauges) from the catalog")
            return self._result(values=form_data)
        chars = compute_pulse_characteristics(
            state.equipment_properties, form_data, state.sampling_interval, self.om)
        if chars is None:
            self.errors.append("Pulse characteristics need the striker velocity and the bars")
            return self._result(values=form_data)
        apply_pulse_uncertainties(form_data, chars)
        state.pulse_characteristics = chars

        try:
            self._windows(state, choices, chars, windows)
            state.segmentation_form_data = choices["segmentation"]
            P.segment_pulses(state, self._pulses())
            self._align(state, choices, shifts, seed)
            P.calculate(state, self.om)
            P.evaluate_metrics(state, self.om)
        except (ValueError, RuntimeError, KeyError) as exc:
            self.errors.append(f"Analysis failed: {type(exc).__name__}: {exc}")
            return self._result(values=form_data)
        state.export_form_data = {DYN + "isAssessmentOverridden": False, **choices["export"]}

        self._checks(state, report_dir, run_search_checks)
        self._summary(state)
        return self._write(state, form_data, user)

    def _pulses(self) -> tuple[str, ...]:
        from dynamat.mechanical.shpb import pipeline as P

        return P.ELASTIC_PULSES if self.is_elastic else P.SPECIMEN_PULSES

    def _gauges(self, state: AnalysisState, raw: RawInput) -> None:
        for channel in ("incident", "transmitted"):
            given = raw.gauges.get(channel)
            if given:
                state.gauge_mapping[channel] = self.form.uri(str(given).strip())
            if not state.gauge_mapping.get(channel):
                self.errors.append(f"No {channel} strain gauge (RawInput.gauges or the conditions)")

    def _daq(self, raw: RawInput) -> dict[str, dict[str, Any]]:
        """``state.daq_config``: the ontology defaults, overridden per channel."""
        from dynamat.ontology.query.form_defaults import class_defaults

        defaults = class_defaults(self.om, _DAQ_CLASS)
        form = self._form(_DAQ_CLASS, "DAQ channel")
        out: dict[str, dict[str, Any]] = {}
        for channel in ("incident", "transmitted"):
            values = {**defaults, **form.normalise(raw.daq.get(channel) or {})}
            out[channel] = {key: values.get(DYN + local) for local, key in _DAQ_KEYS.items()}
        return out

    def _choices(
        self, analysis: Mapping[str, Mapping[str, Any]], realign: bool = False,
        session: list[tuple[Graph, URIRef]] | None = None, *, drop_overrides: bool = False,
    ) -> dict[str, Any]:
        """Per-sub-record analysis choices: ontology defaults <- the stored record's <- the caller's.

        The stored layer exists on an edit of an analysed record: its
        detection (per pulse), segmentation and alignment inputs, so a
        re-analysis starts from the operator's choices instead of the
        ontology's.  Outputs are never carried (:data:`_OUTPUT_FIELDS`);
        the requested search box (and its region) and the stored search
        are, read in either schema by
        :mod:`~dynamat.mechanical.shpb.io.shift_search`
        (``"alignment_search"``: its first seed and chosen run), so a
        stored seeded search re-runs.
        A fitness weight the stored alignment lacks is its value when
        the record was aligned
        (:func:`~dynamat.mechanical.shpb.pipeline.absent_weights`), never
        the current default.  *realign* drops the stored alignment inputs
        (the box, weights, k-linear, region and search).  The detection
        takes, under the stored layer, the modal k-trials / separation /
        metric of the *session* records (:meth:`_session_records`).
        ``"chosen"`` keys record which fields the stored record or the
        caller set (the search region and the pulse points use them).

        The operator value pairs
        (:mod:`~dynamat.mechanical.shpb.io.operator_values`): the stored
        layer carries a setting (``operator_values.SETTINGS``) only as the operator's value, never a computed one (recomputed);
        ``"stored_windows"`` / ``"stored_shifts"`` are the stored
        operator windows and shifts.  *drop_overrides* leaves all of them
        out; *realign* keeps them.

        The response end (``dyn:hasResponseEndIndex``) is an operator
        value too: the stored one is carried (*realign* too, since it moves
        with the shifts), with the segment length it was set in
        (``"response_end_frame"``, the stored ``dyn:hasCenteredSegmentPoints``:
        an alignment in another length clears it); *drop_overrides* drops
        it; the caller's (``0``: none) replaces it.  An elastic test takes
        none.
        """
        from dynamat.mechanical.shpb.io import operator_values as OV
        from dynamat.mechanical.shpb.io import response_end as RE
        from dynamat.mechanical.shpb.io import shift_search as SS
        from dynamat.mechanical.shpb.io.record_writer import DETECTION_LINKS
        from dynamat.mechanical.shpb.pipeline import absent_weights
        from dynamat.ontology.query.form_defaults import class_defaults, sub_record_defaults

        keep = not drop_overrides
        out: dict[str, Any] = {"stored_windows": {}, "stored_shifts": (None, None)}
        # Analysis choices keep their zeros (a 0 weight is a choice; FormValues keep_zeros).
        detection_form = self._form(_DETECTION_CLASS, "pulse detection", keep_zeros=True)
        common = detection_form.normalise(analysis.get("detection") or {})
        sources: dict[str, str] = {}
        for pulse, link in DETECTION_LINKS.items():
            stored = self._stored_sub_record(link, detection_form)
            if keep:
                stored.update(self._stored_operator_settings(link, OV.PULSE_SETTINGS))
                window = self._stored_pair(link, None).user
                if window is not None:
                    out["stored_windows"][pulse] = window
            given = {**common, **detection_form.normalise(analysis.get(pulse) or {})}
            # The session lends its modal values to a new analysis only: an
            # analysed record keeps its own detection (its computed k-trials
            # are the default, its operator's are in the stored layer).
            modal = ({} if self._has_sub_record(link)
                     else _session_detection(session or [], link, detection_form))
            out[pulse] = {**sub_record_defaults(self.om, _DETECTION_CLASS, link), **modal, **stored, **given}
            out[f"{pulse}_chosen"] = set(stored) | set(given)
            sources[pulse] = ("given" if set(given) & _SESSION_DETECTION else "stored" if stored
                              else f"session ({len(session or [])})" if modal else "default")
        self.out["detection_source"] = sources
        segmentation_form = self._form(_SEGMENTATION_CLASS, "segmentation", keep_zeros=True)
        stored_segmentation = self._stored_sub_record(DYN + "hasSegmentationParams", segmentation_form)
        if keep:
            stored_segmentation.update(self._stored_operator_settings(DYN + "hasSegmentationParams",
                                                                      OV.SEGMENTATION_SETTINGS))
        out["segmentation"] = {**class_defaults(self.om, _SEGMENTATION_CLASS), **stored_segmentation,
                               **segmentation_form.normalise(analysis.get("segmentation") or {})}
        alignment_form = self._form(_ALIGNMENT_CLASS, "alignment", keep_zeros=True)
        given_raw = dict(analysis.get("alignment") or {})
        given_box = self._given_box(given_raw)
        given = {**alignment_form.normalise(given_raw), **given_box}
        for prop in list(given):
            if prop in alignment_form.fields and alignment_form.fields[prop].is_read_only:
                self.errors.append(f"{curie(prop)} is an alignment output; pass shifts= or seed=")
                given.pop(prop)
        stored = self._stored_sub_record(DYN + "hasAlignmentParams", alignment_form)
        stored_search = None
        if self._has_sub_record(DYN + "hasAlignmentParams"):
            if realign:
                stored = {}
            else:
                graph, test = self._stored
                stored = {**absent_weights(stored), **stored,
                          **SS.read_box(graph, test, is_elastic=self.is_elastic)}
                stored_search = self._stored_search()
            if keep:
                stored.update(self._stored_operator_settings(DYN + "hasAlignmentParams", (OV.FRONT_THRESHOLD,)))
                out["stored_shifts"] = SS.user_shifts(self._stored_search(), is_elastic=self.is_elastic)
        # The response end: the stored one with the length it was set in
        # (realign keeps it, drop_overrides drops it), the caller's over it.
        stored.pop(RE.RESPONSE_END, None)
        out["response_end_frame"] = None
        if keep and not self.is_elastic and self._stored is not None:
            graph, test = self._stored
            stored_end = RE.read_response_end(graph, test)
            if stored_end is not None:
                stored[RE.RESPONSE_END] = stored_end
                align = graph.value(test, URIRef(DYN + "hasAlignmentParams"))
                frame = graph.value(align, URIRef(RE.SEGMENT_POINTS_COPY)) if align is not None else None
                out["response_end_frame"] = None if frame is None else int(frame.toPython())
        if RE.RESPONSE_END in given:
            out["response_end_frame"] = None   # set on the segment this analysis aligns
            if self.is_elastic and RE.response_end_of(given) is not None:
                self.errors.append("An elastic test has no specimen response to end "
                                   "(dyn:hasResponseEndIndex)")
            if RE.response_end_of(given) is None:
                given.pop(RE.RESPONSE_END)
                stored.pop(RE.RESPONSE_END, None)
        out["alignment"] = {**class_defaults(self.om, _ALIGNMENT_CLASS), **stored, **given}
        out["alignment_search"] = stored_search
        out["alignment_record"] = stored
        out["alignment_given"] = set(stored) | set(given)
        out["alignment_stored"] = set(stored)
        out["alignment_caller"] = set(given)
        out["export"] = {}
        if self._stored is not None:   # the consensus exclusions are the test's, not the analysis's
            from dynamat.mechanical.shpb.io.ttl_loader import CONSENSUS_EXCLUSION_FIELDS

            graph, test = self._stored
            for prop in CONSENSUS_EXCLUSION_FIELDS:
                value = graph.value(test, URIRef(prop))
                if value is not None:
                    out["export"][prop] = value.toPython() if prop in _EXPORT_FLAGS else str(value)
        for key, value in (analysis.get("export") or {}).items():
            prop = self.form.uri(str(key).strip())
            if prop in _EXPORT_FLAGS:
                out["export"][prop] = as_bool(value)
            elif prop in _EXPORT_REASONS:
                out["export"][prop] = str(value).strip()
            else:
                self.errors.append(f"{curie(prop)} is not an export choice "
                                   f"({', '.join(curie(p) for p in (*_EXPORT_FLAGS, *_EXPORT_REASONS))})")
        return out

    def _session_records(self, state: AnalysisState) -> list[tuple[Graph, URIRef]]:
        """The analysed specimen-test records of this test's session: same date, bars and gauges.

        Each specimen folder's ``*_SHPBTest.ttl`` whose text names the
        test date and carries an alignment is parsed and kept when its
        ``dyn:hasTestDate``, ``dyn:hasIncidentBar`` /
        ``dyn:hasTransmissionBar`` and ``dyn:hasIncidentStrainGauge`` /
        ``dyn:hasTransmissionStrainGauge`` equal this test's (this test's
        own record excluded).  Elastic tests have no session here.
        """
        if self.is_elastic:
            return []
        conditions = state.equipment_form_data or {}
        date = _id_date(conditions.get(HAS_TEST_DATE))
        wanted = {DYN + "hasIncidentBar": conditions.get(DYN + "hasIncidentBar"),
                  DYN + "hasTransmissionBar": conditions.get(DYN + "hasTransmissionBar"),
                  INCIDENT_GAUGE: state.gauge_mapping.get("incident"),
                  TRANSMISSION_GAUGE: state.gauge_mapping.get("transmitted")}
        if not date or not all(wanted.values()):
            return []
        iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        found = []
        for root in config.specimen_roots():
            for ttl in sorted(Path(root).glob("*/*_SHPBTest.ttl")):
                if self.ttl is not None and ttl.resolve() == self.ttl.resolve():
                    continue
                try:
                    text = ttl.read_text(encoding="utf-8")
                except OSError as exc:
                    logger.debug("Session scan skips %s: %s", ttl, exc)
                    continue
                if f'"{iso}"' not in text or "hasAlignmentParams" not in text:
                    continue
                graph = Graph()
                try:
                    graph.parse(ttl, format="turtle")
                except Exception as exc:  # any parser failure: not a usable neighbour
                    logger.debug("Session scan cannot read %s: %s", ttl, exc)
                    continue
                for node in graph.subjects(RDF.type, URIRef(SHPB_CLASS)):
                    same = str(graph.value(node, URIRef(HAS_TEST_DATE)) or "")[:10] == iso and all(
                        str(graph.value(node, URIRef(p)) or "") == str(v) for p, v in wanted.items())
                    if same and graph.value(node, URIRef(DYN + "hasAlignmentParams")) is not None:
                        found.append((graph, node))
        return found

    def _has_sub_record(self, link: str) -> bool:
        """The stored record (edit) links a sub-record by *link*."""
        if self._stored is None:
            return False
        graph, test = self._stored
        return graph.value(test, URIRef(link)) is not None

    def _stored_sub_record(self, link: str, form: FormValues) -> dict[str, Any]:
        """The stored record's analysis inputs on the sub-record behind *link* (edit only).

        Form fields only, outputs and read-only fields left out
        (:data:`_OUTPUT_FIELDS`), normalised as the caller's values are.
        The alignment's box and search are not form fields: they are read
        with :mod:`~dynamat.mechanical.shpb.io.shift_search`.
        """
        if self._stored is None:
            return {}
        graph, test = self._stored
        node = graph.value(test, URIRef(link))
        if node is None:
            return {}
        inputs = {prop: value for prop, value in record_values(graph, node).items()
                  if prop in form.fields and prop not in _OUTPUT_FIELDS and prop not in _PAIR_SETTINGS
                  and not form.fields[prop].is_read_only}
        return form.normalise(inputs)

    def _stored_pair(self, link: str, prop: str | None) -> Any:
        """The stored record's operator value pair of *prop* (``None``: the window) on the sub-record behind *link*."""
        from dynamat.mechanical.shpb.io import operator_values as OV

        if self._stored is None:
            return OV.StoredPair()
        graph, test = self._stored
        node = graph.value(test, URIRef(link))
        if node is None:
            return OV.StoredPair()
        return OV.read_window(graph, node) if prop is None else OV.read_setting(graph, node, prop)

    def _stored_operator_settings(self, link: str, props: tuple[str, ...]) -> dict[str, Any]:
        """The stored operator values of *props* on the sub-record behind *link* (computed ones are recomputed)."""
        out = {}
        for prop in props:
            user = self._stored_pair(link, prop).user
            if user is not None:
                out[prop] = user
        return out

    def _stored_search(self) -> ShiftSearch | None:
        """The stored record's shifts and search, either schema (:func:`~dynamat.mechanical.shpb.io.shift_search.read_shift_search`)."""
        from dynamat.mechanical.shpb.io import shift_search as SS

        if self._stored is None:
            return None
        graph, test = self._stored
        return SS.read_shift_search(graph, test, is_elastic=self.is_elastic)

    def _given_box(self, given: dict[str, Any]) -> dict[str, Any]:
        """The caller's search box in ``analysis["alignment"]``, popped from *given* as bounds dicts.

        ``{"hasTransmittedShift": {"lower_bound": lo, "upper_bound": hi}}``
        (or ``[lo, hi]``), the reflected one alike; a box has lower <
        upper (the operator's shift is ``shifts=``, recorded beside the
        computed one: a pinned box no longer sets it).  The deprecated
        min / max keys are refused with the replacement named.
        """
        from dynamat.mechanical.shpb.io import shift_search as SS

        out: dict[str, Any] = {}
        for key in list(given):
            prop = self.form.uri(str(key).strip())
            if prop in _LEGACY_BOX_KEYS:
                given.pop(key)
                axis = "Transmitted" if "Transmitted" in prop else "Reflected"
                self.errors.append(f"{curie(prop)} is deprecated: give the box as "
                                   f'{{"has{axis}Shift": {{"lower_bound": ..., "upper_bound": ...}}}}')
                continue
            if prop not in SS.SHIFT_PROPERTIES.values():
                continue
            raw = given.pop(key)
            if prop == SS.REFLECTED_SHIFT and self.is_elastic:
                self.errors.append("an elastic test has no reflected shift to search")
                continue
            try:
                if isinstance(raw, Mapping):
                    lower, upper = raw["lower_bound"], raw["upper_bound"]
                else:
                    lower, upper = raw
                lower, upper = int(round(float(lower))), int(round(float(upper)))
            except (KeyError, TypeError, ValueError):
                self.errors.append(f"{curie(prop)}: a search box is "
                                   f'{{"lower_bound": ..., "upper_bound": ...}} in samples, not {raw!r}')
                continue
            if lower >= upper:
                self.errors.append(f"{curie(prop)}: lower bound {lower} is not below upper bound {upper} "
                                   f"(to set the shift, pass shifts=: the operator's shift)")
                continue
            out[prop] = SS.box_dict(lower, upper)
        return out

    def _windows(
        self, state: AnalysisState, choices: dict[str, Any], chars: dict[str, Any],
        windows: Mapping[str, tuple[int, int]] | None,
    ) -> None:
        from dynamat.mechanical.shpb import pipeline as P

        pulses = self._pulses()
        for pulse in pulses:
            form = dict(choices[pulse])
            # The striker's 2L/C (the computed value) unless the stored record or the caller set one.
            points = P.derived_pulse_points(chars, choices[f"{pulse}_chosen"])
            if points is not None:
                form[DYN + "hasPulsePoints"] = points
            state.detection_form_data[pulse] = form
        n_samples = len(state.raw_df)
        if windows is not None:
            # The hand-set rule the wizard applies to a loaded record's operator windows.
            user = P.check_windows(windows, pulses, n_samples)
        else:
            user = {}
            for pulse, window in (choices.get("stored_windows") or {}).items():
                if pulse in pulses:
                    user.update(P.check_windows({pulse: window}, [pulse], n_samples))
        # The computed windows, always: the detector with the parameters in effect.
        computed = P.detect_windows(state, pulses, missing_ok=bool(user))
        missing = [p for p in pulses if p not in computed and p not in user]
        if missing:
            raise RuntimeError(f"no {', '.join(missing)} window detected; pass windows=")
        for pulse in user:
            if pulse not in computed:
                self.warnings.append(f"No {pulse} window detected: the operator's is recorded without "
                                     f"a computed one")
        state.computed_windows, state.user_windows = dict(computed), dict(user)
        found = P.settle_windows(state, pulses)
        sources = {p: USER_SOURCE if p in state.user_windows else COMPUTED_SOURCE for p in pulses}
        self.out.update(windows=dict(found), computed_windows=dict(computed), window_sources=sources,
                        window_source=USER_SOURCE if state.user_windows else COMPUTED_SOURCE)

    def _align(
        self, state: AnalysisState, choices: dict[str, Any], shifts: tuple[int, ...] | None,
        seed: int | None,
    ) -> None:
        """The seeded search (the computed shifts), with the operator's shifts in effect over them.

        The operator's shifts are ``shifts=`` or the stored record's
        (``choices["stored_shifts"]``); they never pin the search box: the
        search runs as below, and each operator shift that differs from
        the computed one is applied and stored beside it
        (:func:`~dynamat.mechanical.shpb.io.shift_search.with_overrides`).
        With operator shifts on every axis an ask is a warning (the
        computed value is uncertain, the operator's is in effect), and a
        record with no search box at all keeps the operator's shifts
        alone.

        Replay or search is
        :func:`~dynamat.mechanical.shpb.pipeline.search_mode`'s rule, the
        one the wizard's alignment page applies to a loaded record, run by
        :func:`~dynamat.mechanical.shpb.pipeline.align_shifts`: an edit
        whose search inputs (box, weights, k-linear, first seed) the
        caller leaves unchanged -> one seeded search on the stored choice's
        box and seed, the replay of the stored search (an operator's record
        with its own fitness, a record aligned by the ensemble exactly; a
        reproduced search keeps its evidence).  Otherwise the search
        region, in order: a box the caller gave
        (``analysis["alignment"]``, over the stored one) -> the two-pass
        seeded ensemble on that box, not widened (a bound hit is an ask);
        the stored record's box under a changed weight, k-linear or
        ``seed=`` -> the ensemble on it, not widened; else the box around
        the v2 rules' shift pair
        (:func:`~dynamat.mechanical.shpb.pipeline.toe_search_bounds`), else
        around the geometric shift pair -> the ensemble, widened once when
        its pass-1 median sits on a bound
        (:func:`~dynamat.mechanical.shpb.pipeline.automatic_search_box`,
        the rule the wizard's alignment page opens a new analysis on).  The session's neighbouring
        records are not a rung: centred on their median raw lag, the box
        missed the fitness's optimum on records that differ from their
        session (95 operator-revised analyses: 6 asks and one silent wrong
        pair at +/- 250 / 500, no gain in agreement; 2026-10-15).  The
        requested box and its region (``dyn:hasShiftSearchRegion``: given /
        toe / geometric; a stored box keeps its region) are the alignment
        inputs the record stores; the region that decided is
        ``SHPBSaveResult.search_region``, the passes ``alignment_search``;
        an ask is an error (the operator gives the bounds or the shifts).

        An elastic test has one shift, the transmitted one: no reflected
        box or shift is searched or stored.
        """
        from dynamat.mechanical.shpb import pipeline as P
        from dynamat.mechanical.shpb.core.pulse_alignment import DEFAULT_SEARCH_SEED
        from dynamat.mechanical.shpb.io import response_end as RE
        from dynamat.mechanical.shpb.io import shift_search as SS

        form = dict(choices["alignment"])
        # The frame of a carried response end is the length it was set in
        # (an alignment in another length clears it); else this one.
        frame = choices.get("response_end_frame")
        form[RE.SEGMENT_POINTS_COPY] = frame if frame is not None else P.segment_points(state)
        end_before = RE.response_end_of(form)
        stored_search: ShiftSearch | None = choices.get("alignment_search")
        stored_seed = stored_search.first_seed if stored_search is not None else None
        seed = int(seed if seed is not None else stored_seed if stored_seed is not None else DEFAULT_SEARCH_SEED)
        if self.is_elastic:
            form.pop(SS.REFLECTED_SHIFT, None)
        state.alignment_form_data = form
        state.loaded_shift_search = stored_search
        expected = P.expected_shifts(state, self.om)
        self.out.update(expected_shifts=expected, seed=seed)
        axes = ("transmitted",) if self.is_elastic else ("transmitted", "reflected")
        required = [SS.SHIFT_PROPERTIES[axis] for axis in axes]

        user_t, user_r = (self._given_shifts(shifts) if shifts is not None
                          else choices.get("stored_shifts") or (None, None))
        if self.is_elastic:
            user_r = None
        every_axis = user_t is not None and (self.is_elastic or user_r is not None)
        stored, caller = choices["alignment_stored"], choices["alignment_caller"]
        mode = P.search_mode(choices["alignment_record"], form, is_elastic=self.is_elastic,
                             stored_seed=stored_seed, seed=seed)
        if mode == "replay":
            region, box, widen = "stored", None, False
        elif any(p in caller for p in required) and all(p in stored | caller for p in required):
            region, box, widen = "given", None, False
            form[SS.SHIFT_SEARCH_REGION] = SS.REGION_INDIVIDUALS["given"]
        elif all(p in stored for p in required):
            region, box, widen = "stored", None, False
        elif (auto := P.automatic_search_box(state, self.om)) is not None:
            region, box, widen = auto[0], auto[1:3], True
            if auto[3] is not None:
                self.out["search_centre"] = auto[3]
        elif every_axis:
            region = None
        else:
            raise ValueError("no bar geometry for the search region (gauge distances, "
                             "wave speeds); pass the search bounds")
        if region is None:
            # Nothing to search: the operator's shifts alone (no computed sibling).
            self.warnings.append("No search box (no stored or given box, no bar geometry): the "
                                 "operator's shifts are recorded without computed ones")
            state.shift_search = SS.ShiftSearch(int(user_t), int(user_r or 0), USER_SOURCE, USER_SOURCE)
            P.apply_stored_shifts(state)
            bounds = ((int(user_t),) * 2, (0, 0) if self.is_elastic else (int(user_r),) * 2)
        else:
            if box is not None:
                form[SS.TRANSMITTED_SHIFT] = SS.box_dict(*box[0])
                if not self.is_elastic:
                    form[SS.REFLECTED_SHIFT] = SS.box_dict(*box[1])
                form[SS.SHIFT_SEARCH_REGION] = SS.REGION_INDIVIDUALS[region]
            box_t = SS.box_of(form, "transmitted")
            box_r = (0, 0) if self.is_elastic else SS.box_of(form, "reflected")
            result = P.align_shifts(state, mode=mode, bounds_t=box_t, bounds_r=box_r, seed=seed, widen=widen,
                                    stored=stored_search)
            for ask in result.asks:
                (self.warnings if every_axis else self.errors).append(
                    f"Alignment: {ask.message}; {ask.answer}"
                    + ("; the operator's shifts are in effect" if every_axis else ""))
            self.out.update(alignment_search=result.to_dict(), search_region=region,
                            seed=state.shift_search.seed if state.shift_search.seed is not None else result.seed)
            bounds = (result.bounds_t, (0, 0) if self.is_elastic else result.bounds_r)
            if mode == "search" and not result.asks and len(result.passes) >= 2:
                # pass 2 (the last pass): its spread and the members agreeing with the choice
                last = result.passes[-1]
                self.out.update(ensemble_spread=last.spread,
                                member_agreement=(last.agreement(result.shifts), len(last.shifts)))
            if user_t is not None or user_r is not None:
                state.shift_search = SS.with_overrides(state.shift_search, user_t, user_r,
                                                       is_elastic=self.is_elastic)
                P.apply_stored_shifts(state)
        search = state.shift_search
        computed = search.shifts if COMPUTED_SOURCE in (search.source_t, search.source_r) else None
        self.out.update(shifts=search.applied, shift_source=search.source(self.is_elastic), search_bounds=bounds,
                        computed_shifts=computed, shift_search=search.to_dict())
        self._check_response_end(state, end_before, carried=RE.RESPONSE_END in choices["alignment_stored"]
                                 and RE.RESPONSE_END not in choices["alignment_caller"],
                                 stored_search=stored_search)

    def _check_response_end(self, state: AnalysisState, end_before: int | None, *, carried: bool,
                            stored_search: ShiftSearch | None) -> None:
        """The response end after the alignment: cleared by a new length, moved shifts, or out of range.

        A carried end the alignment cleared (set in another segment length)
        and a carried end under shifts other than the stored ones are
        warnings (a second look); an end before t = 0 or past the segment
        is an error
        (:func:`~dynamat.mechanical.shpb.pipeline.response_end_problem`).
        """
        from dynamat.mechanical.shpb import pipeline as P

        end = P.response_end(state)
        self.out["response_end"] = end
        if end_before is not None and end is None and not self.is_elastic:
            self.warnings.append(f"The stored response end ({end_before}) was set in another segment "
                                 f"length and was cleared: give it again on this segment "
                                 f"(analysis alignment hasResponseEndIndex)")
            return
        if carried and end is not None and stored_search is not None \
                and tuple(state.shift_search.applied) != tuple(stored_search.applied):
            self.warnings.append(f"The shifts changed since the response end was set (T, R "
                                 f"{tuple(stored_search.applied)} -> {tuple(state.shift_search.applied)}): "
                                 f"check that sample {end} still marks the end of the response")
        problem = P.response_end_problem(state)
        if problem:
            self.errors.append(f"Response end: {problem}")

    def _given_shifts(self, shifts: tuple[int, ...]) -> tuple[int, int]:
        """``(T, R)`` from ``shifts=``: two values, or one (or ``(T, 0)``) on an elastic test."""
        values = tuple(int(v) for v in shifts)
        if self.is_elastic:
            if len(values) == 1 or (len(values) == 2 and values[1] == 0):
                return values[0], 0
            raise ValueError(f"an elastic test has one shift, the transmitted one: shifts=(T,), "
                             f"not {values}")
        if len(values) != 2:
            raise ValueError(f"shifts= takes (transmitted, reflected), not {values}")
        return values

    def _checks(self, state: AnalysisState, report_dir: Path | None, run_search: bool) -> None:
        from dynamat.mechanical.shpb.checks import check_inputs_from_state, run_checks, write_diagnostics

        try:
            report = run_checks(check_inputs_from_state(
                state, self.om, test_id=self.test_id, run_search=run_search,
                search=self.out.get("alignment_search")))
        except Exception as exc:  # the checks inform; their failure never blocks the record
            logger.warning("Acceptance checks failed to run: %s", exc, exc_info=True)
            self.warnings.append(f"Acceptance checks could not run: {exc}")
            return
        self.out["checks"] = report
        if report_dir is not None:
            self.out["diagnostics"] = write_diagnostics(report, report_dir)

    def _summary(self, state: AnalysisState) -> None:
        """The dashboard's view of the analysis (:func:`~dynamat.mechanical.shpb.report.analysis_summary`)."""
        from dynamat.mechanical.shpb.report import analysis_summary

        try:
            self.out["summary"] = analysis_summary(state, self.om)
        except Exception as exc:  # the summary informs; its failure never blocks the record
            logger.warning("Analysis summary failed: %s", exc, exc_info=True)
            self.warnings.append(f"Analysis summary could not be computed: {exc}")

    # -- write -----------------------------------------------------------

    def _write(self, state: AnalysisState, form_data: dict[str, Any], user: str | None) -> SHPBSaveResult:
        from dynamat.mechanical.shpb.io.record_writer import write_test_bundle

        record = write_test_bundle(
            state, ontology_manager=self.om, user=user, stage=self.stage,
            is_new=self.mode == "create", dry_run=self.dry_run,
        )
        self.errors.extend(record.errors)
        if record.written and not record.linked_specimen and not self.is_elastic:
            self.warnings.append(f"{self.test_id} is written but the specimen TTL could not be "
                                 f"linked (dyn:hasSHPBCompressionTest)")
        gate = record.report.to_validation_result() if record.report is not None else None
        return self._result(values=form_data, gate=gate, record=record, written=record.written,
                            ttl=record.ttl_path or self.ttl)

    def _result(
        self, *, values: dict[str, Any] | None = None, gate: ValidationResult | None = None,
        record: RecordWriteResult | None = None, written: bool = False, ttl: Path | None = None,
    ) -> SHPBSaveResult:
        return SHPBSaveResult(
            test_id=self.test_id, specimen_id=self.specimen_id, stage=self.stage, mode=self.mode,
            dry_run=self.dry_run, is_elastic=self.is_elastic, written=written, ttl_path=ttl or self.ttl,
            values=dict(values or {}), gate=gate, record=record,
            errors=tuple(self.errors), warnings=tuple(self.warnings),
            **self.out,
        )


def analysis_choices(ttl: Path | str) -> dict[str, Any]:
    """
    The operator values a stored test record applied, as an ``analyze --choices`` file.

    The values the record's analysis used (an operator value where one is
    set, else the computed one), read in any schema the platform has
    written (:mod:`~dynamat.mechanical.shpb.io.operator_values`,
    :mod:`~dynamat.mechanical.shpb.io.shift_search`; legacy literals and
    flat window fields included): each pulse's window and detection
    settings, the shifts, ``dyn:hasFrontThreshold``,
    ``dyn:hasResponseEndIndex`` (the operator's alone) and the
    segmentation settings.  Given back to
    :func:`save_shpb_test` (``dynamat shpb analyze ... --choices``) they
    are the operator's values: each one equal to the method's computed
    value is stored as computed, a different one as the operator's beside
    it.  The migration of a record to its values at another commit reads
    that version (``git show <commit>:<file>``) through this function.

    Parameters
    ----------
    ttl : path-like
        A ``*_SHPBTest.ttl`` (or an elastic test's TTL).

    Returns
    -------
    dict
        JSON-ready: ``"windows"`` (pulse -> ``[start, end]``), ``"shifts"``
        (``[T, R]``; ``[T]`` on an elastic test), one object per pulse
        (its numeric detection settings and ``hasKTrials``), ``"alignment"``
        (``hasFrontThreshold``, ``hasResponseEndIndex``), ``"segmentation"``
        (``hasSegmentPoints``, ``hasSegmentThreshold``,
        ``hasSegmentSignTolerance``);
        a value the record lacks is left out.

    Raises
    ------
    ValueError
        The file holds no ``dyn:SHPBCompression``.
    """
    from dynamat.mechanical.shpb.io import operator_values as OV
    from dynamat.mechanical.shpb.io import response_end as RE
    from dynamat.mechanical.shpb.io import shift_search as SS
    from dynamat.mechanical.shpb.io.record_writer import DETECTION_LINKS

    graph = Graph()
    graph.parse(str(ttl), format="turtle")
    test = next(iter(graph.subjects(RDF.type, URIRef(SHPB_CLASS))), None)
    if test is None:
        raise ValueError(f"{ttl} holds no dyn:SHPBCompression")
    is_elastic = SS.is_elastic_test(graph, test)

    def stored_settings(node: Any, props: tuple[str, ...]) -> dict[str, Any]:
        values = {prop: OV.read_setting(graph, node, prop).effective for prop in props}
        return {prop[len(DYN):]: value for prop, value in values.items() if value is not None}

    out: dict[str, Any] = {"windows": {}}
    for pulse, link in DETECTION_LINKS.items():
        node = graph.value(test, URIRef(link))
        if node is None:
            continue
        window = OV.read_window(graph, node).effective
        if window is not None:
            out["windows"][pulse] = [int(window[0]), int(window[1])]
        pulse_choices = stored_settings(node, OV.PULSE_SETTINGS)
        if pulse_choices:
            out[pulse] = pulse_choices
    if not out["windows"]:
        out.pop("windows")
    search = SS.read_shift_search(graph, test, is_elastic=is_elastic)
    if search is not None:
        t, r = search.applied
        out["shifts"] = [int(t)] if is_elastic else [int(t), int(r)]
    align = SS.alignment_node(graph, test)
    if align is not None:
        threshold = OV.read_setting(graph, align, OV.FRONT_THRESHOLD).effective
        if threshold is not None:
            out["alignment"] = {"hasFrontThreshold": float(threshold)}
        end = RE.read_response_end(graph, test)
        if end is not None:
            out.setdefault("alignment", {})["hasResponseEndIndex"] = int(end)
    segmentation = graph.value(test, URIRef(DYN + "hasSegmentationParams"))
    choices = stored_settings(segmentation, OV.SEGMENTATION_SETTINGS) if segmentation is not None else {}
    if "hasSegmentPoints" not in choices and align is not None:
        legacy = graph.value(align, URIRef(DYN + "hasCenteredSegmentPoints"))
        if legacy is not None:
            choices["hasSegmentPoints"] = int(legacy.toPython())
    if choices:
        out["segmentation"] = choices
    return out


def _session_detection(session: list[tuple[Graph, URIRef]], link: str, form: FormValues) -> dict[str, Any]:
    """The modal :data:`_SESSION_DETECTION` values of the session records' sub-record behind *link*.

    A neighbour's values are the ones its detection ran with (its
    operator value, else its computed one; either schema).  Lent to a new
    analysis they are operator values: the computed ones are the ontology
    defaults (2026-10-19).
    """
    from collections import Counter

    from dynamat.mechanical.shpb.io import operator_values as OV

    votes: dict[str, Counter] = {}
    for graph, test in session:
        node = graph.value(test, URIRef(link))
        if node is None:
            continue
        plain = record_values(graph, node)
        for prop in _SESSION_DETECTION:
            value = OV.read_setting(graph, node, prop).effective if prop in OV.SETTINGS else plain.get(prop)
            if value is not None:
                if prop == OV.K_TRIALS:
                    value = ",".join(f"{v:g}" for v in OV.k_list(value))
                votes.setdefault(prop, Counter())[str(value)] += 1
    modal = {prop: counts.most_common(1)[0][0] for prop, counts in votes.items()}
    return form.normalise(modal) if modal else {}


def _id_date(value: Any) -> str | None:
    """``YYYYMMDD`` of a ``dyn:hasTestDate`` value (``2026-04-11``, a date), or ``None``."""
    if value is None:
        return None
    if isinstance(value, Mapping):
        value = value.get("value")
    text = str(value or "").strip()[:10].replace("-", "")
    return text if len(text) == 8 and text.isdigit() else None
