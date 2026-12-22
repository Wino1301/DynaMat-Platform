"""
Re-load helper — populate an SHPB analysis state from an existing TTL.

Role
----
Parses a previously-exported SHPB test TTL (one written by
:class:`ExportPage`) and rebuilds the per-stage form-data dicts that
the wizard pages expect, so the user can re-open and re-run an
analysis with the same parameters. Sets ``state._loaded_from_previous``
so each page's ``_restore_*`` hook knows to use the loaded values
rather than re-discovering them, and ``state.loaded_test_ttl`` to the
file it read, so the export page can tell an edit of this test from a
fresh analysis written over it.

**This is the single TTL→params parser for SHPB.**  It lives here, in the
Qt-free ``mechanical`` layer, rather than under ``gui/`` so that the wizard's
re-analysis path and any headless regenerator share one implementation and
cannot drift apart.  It never imports Qt and never instantiates the wizard's
state class — it writes to any object satisfying :class:`SHPBStateLike`.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` — root instance; pulled apart into per-stage
  form data
- ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams`` /
  ``dyn:AlignmentParams`` — sub-instance classes; one BNode each in
  the loaded TTL.  ``dyn:SegmentationParams`` carries
  ``dyn:hasSegmentPoints`` / ``dyn:hasSegmentThreshold`` /
  ``dyn:hasSegmentSignTolerance``; the last is absent from TTLs
  written before the parameter existed and reads as 0.0 there.
- ``dyn:DAQChannelConfig`` — per-channel DAQ instance carrying
  ``dyn:hasADCFullScale`` / ``dyn:hasADCBits`` /
  ``dyn:hasTriggerThreshold``; linked from the test via
  ``dyn:hasIncidentDAQConfig`` / ``dyn:hasTransmissionDAQConfig`` and
  hydrated into ``state.daq_config`` so re-exports preserve the
  SHACL-required clipping-detection metadata
- ``dyn:hasChecksum`` — on the raw ``dyn:AnalysisFile``, compared with the
  CSV when it is loaded (:attr:`TestTTLLoader.raw_file_status`)
- ``dyn:ScienceTrustCard`` + ``dqv:QualityMeasurement`` — DQV trust
  card extracted into ``state.metrics_form_data``
- ``dyn:hasTransmittedShift`` / ``dyn:hasReflectedShift`` /
  ``dyn:hasShiftSearchRegion`` / ``dyn:hasShiftSearch`` /
  ``dyn:hasFrontIndex`` — the alignment's requested box (into
  ``state.alignment_form_data``), results and search (into
  ``state.shift_search``), read in either schema by
  :mod:`dynamat.mechanical.shpb.io.shift_search` (the deprecated
  ``dyn:hasTransmittedShiftValue`` / ``dyn:hasTransmittedSearchMin`` /
  ``dyn:hasAlignmentSeed`` / ``dyn:hasShiftSource`` of a record written
  before 2026-10-16 included)
- ``dyn:hasPulseWindow`` / the detection and segmentation settings /
  ``dyn:hasFrontThreshold`` — operator value pairs, read by
  :mod:`dynamat.mechanical.shpb.io.operator_values` (the legacy flat
  window fields and plain literals included): the form data gets the
  value the record applied, ``state.operator_settings`` the operator's,
  ``state.computed_windows`` / ``state.user_windows`` the two windows

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.state.analysis_state` —
  :class:`SHPBAnalysisState`, the wizard's concrete implementation of
  :class:`SHPBStateLike` (imported by the *caller*, never by this module)
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.specimen_selection_page`
  — invokes the loader when the user picks "re-analyse" on an
  existing specimen / elastic test
- :mod:`dynamat.mechanical.shpb.reprocess` — the uncertainty reprocessor;
  reads ``processed/`` rather than re-deriving it from ``raw/``
- :mod:`dynamat.ontology.query.quantity_helpers` — the shared
  ``qudt:QuantityValue`` BNode reader behind every measurement dict this
  loader returns (same shape as ``InstanceQueryBuilder``)
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd
from rdflib import Graph, Namespace, Literal, URIRef, BNode
from rdflib.namespace import RDF

from dynamat.ontology.payload_checksum import NOT_RECORDED, FileStatus, check_file
from dynamat.ontology.query.quantity_helpers import (
    extract_quantity_value_dict,
    is_quantity_value_bnode,
)
from dynamat.ontology.value_roles import is_own_determination

if TYPE_CHECKING:
    from dynamat.ontology.qudt import QUDTManager

logger = logging.getLogger(__name__)

# Namespace string, not imported from the GUI constants module this parser
# used to live beside.  Matches the convention in sibling `mechanical`
# modules (`reprocess`, `sim._rdf`), which each declare it locally.
DYN_NS = "https://dynamat.utep.edu/ontology#"
DYN = Namespace(DYN_NS)
QUDT = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
DQV = Namespace("http://www.w3.org/ns/dqv#")
OA = Namespace("http://www.w3.org/ns/oa#")

# Target unit for state.sampling_interval (SHPB-native timescale)
_SAMPLING_INTERVAL_TARGET_UNIT = str(UNIT.MicroSEC)

#: The export page's consensus exclusions (2026-12-10): one flag per
#: consensus a test informs, and the reason they share.  Export form data,
#: never equipment form data.
CONSENSUS_EXCLUSION_FIELDS = (
    f"{DYN_NS}isExcludedFromEchoSpeedConsensus",
    f"{DYN_NS}isExcludedFromRiseTimeConsensus",
    f"{DYN_NS}hasConsensusExclusionReason",
)

# Properties on SHPBCompression that are not equipment form data: links to
# sub-instances, values the export computes, and the provenance stamps the
# writer sets.  Until 2026-10-13 the per-pulse detection links, the
# analysis files, the rise time, the analysis timestamp and the stamps
# were missing here and leaked into equipment_form_data, so a re-export
# carried them back as if the operator had typed them.
_SUB_INSTANCE_PREDICATES = {
    f"{DYN_NS}hasAlignmentParams",
    f"{DYN_NS}hasSegmentationParams",
    f"{DYN_NS}hasScienceTrustCard",
    f"{DYN_NS}hasDataSeries",
    f"{DYN_NS}hasPulseDetectionParams",
    f"{DYN_NS}hasIncidentDetectionParams",
    f"{DYN_NS}hasTransmittedDetectionParams",
    f"{DYN_NS}hasReflectedDetectionParams",
    f"{DYN_NS}hasIncidentDAQConfig",
    f"{DYN_NS}hasTransmissionDAQConfig",
    f"{DYN_NS}hasAnalysisFile",
    f"{DYN_NS}hasAnalysis",
    f"{DYN_NS}hasCalibrationCertificate",
    f"{DYN_NS}performedOn",
    # Computed by the export from the analysed signal, and its timestamp.
    # (dyn:hasMeasuredWaveSpeed stays: a read-only field of the elastic
    # equipment form; the export recomputes it on a dyn:isEchoUnusable bar
    # and drops it on any other.)
    f"{DYN_NS}hasPulseRiseTime",
    f"{DYN_NS}hasAnalysisTimestamp",
    # The alignment's results and its shift search (alignment form data and
    # state.shift_search, through io.shift_search).
    f"{DYN_NS}hasTransmittedShift",
    f"{DYN_NS}hasReflectedShift",
    f"{DYN_NS}hasFrontIndex",
    f"{DYN_NS}hasShiftSearch",
    # Provenance stamps (dynamat.ontology.provenance)
    f"{DYN_NS}hasCreatedBy",
    f"{DYN_NS}hasCreatedDate",
    f"{DYN_NS}hasModifiedBy",
    f"{DYN_NS}hasModifiedDate",
    f"{DYN_NS}hasAppVersion",
}

# Series type local names → column_mapping keys
_SERIES_TYPE_TO_KEY = {
    "Time": "time",
    "IncidentPulse": "incident",
    "TransmittedPulse": "transmitted",
    "LaserGateSignal": "laser",   # optional raw series (dyn:hasOptionalRawSeries)
}

# PulseDetectionParams URI suffix → detection_form_data key.  The exporter
# writes the long spelling (`..._SHPBTest_incident_detect`); the abbreviated
# forms are kept for TTLs that may predate it.  Checked longest-first so a
# suffix can never shadow another.
_DETECT_URI_SUFFIXES = {
    "_incident_detect": "incident",
    "_transmitted_detect": "transmitted",
    "_reflected_detect": "reflected",
    "_inc_detect": "incident",
    "_trs_detect": "transmitted",
    "_ref_detect": "reflected",
}


class SHPBStateLike(Protocol):
    """The attribute surface :class:`TestTTLLoader` writes to.

    Structural (duck) typing only — nothing is instantiated or subclassed
    from this, and no runtime check is performed.  It exists so the parser
    can populate the wizard's :class:`SHPBAnalysisState` and a headless
    container equally, without this Qt-free module importing the GUI layer.

    Field types mirror ``SHPBAnalysisState``'s declarations; every one is
    optional there, so a headless implementation only needs the attributes
    to exist.
    """

    # -- raw signal + its provenance ------------------------------------
    raw_df: pd.DataFrame | None
    csv_file_path: Path | None
    total_samples: int | None
    column_mapping: dict[str, str]
    gauge_mapping: dict[str, str | None]
    sampling_interval: float | None        # microseconds (μs)
    raw_file_metadata: dict[str, Any] | None
    daq_config: dict[str, dict[str, Any]] | None

    # -- per-stage form data --------------------------------------------
    equipment_form_data: dict[str, Any] | None
    detection_form_data: dict[str, dict[str, Any]]
    segmentation_form_data: dict[str, Any] | None
    alignment_form_data: dict[str, Any] | None
    loaded_alignment_form_data: dict[str, Any] | None
    shift_search: Any | None                    # io.shift_search.ShiftSearch
    loaded_shift_search: Any | None
    computed_windows: dict[str, tuple]          # the stored computed windows
    user_windows: dict[str, tuple]              # the stored operator windows
    pulse_windows: dict[str, tuple]             # the windows the record applied
    operator_settings: dict[str, Any]           # io.operator_values.slot -> operator value
    metrics_form_data: dict[str, Any] | None
    equilibrium_form_data: dict[str, Any] | None   # legacy
    export_form_data: dict[str, Any] | None

    # -- identity + load flag -------------------------------------------
    test_id: str | None
    _loaded_from_previous: bool
    loaded_test_ttl: Path | None


class TestTTLLoader:
    """
    Parse an exported SHPB test TTL back into per-stage analysis state.

    Reads a ``dyn:SHPBCompression`` instance and its linked sub-instances
    (detection, segmentation, alignment, DAQ config, trust card) and writes
    each one back into the corresponding ``*_form_data`` dict on a
    :class:`SHPBStateLike`.  One loader instance holds the parsed graph for
    the duration of a single :meth:`load` call; call it again for another
    TTL rather than sharing state across files.

    Parameters
    ----------
    qudt_manager : QUDTManager or None, optional
        Ontology-driven unit converter, used for unit-sensitive extractions
        such as ``dyn:hasSamplingInterval`` → microseconds.  When omitted,
        those extractions fall back to the raw numeric value in the TTL
        with no unit conversion applied.
    ontology_graph : rdflib.Graph
        Graph holding the property definitions: it tells the striker
        velocity the gate read, which the form holds, from the one the
        record's own analysis took from the incident pulse.

    Attributes
    ----------
    raw_file_status : {"same", "differs", "not recorded", "missing"}
        The raw CSV against the checksum on the record, after :meth:`load`.
        Only reported: a file that differs is loaded all the same.
    _graph : rdflib.Graph or None
        The parsed TTL, set by :meth:`load`.
    _test_uri : rdflib.URIRef or None
        The ``dyn:SHPBCompression`` subject located in the graph.
    _specimen_dir : pathlib.Path or None
        Directory holding the TTL; relative data-file paths resolve against it.

    See Also
    --------
    dynamat.mechanical.shpb.reprocess : Reads ``processed/`` instead of re-deriving.
    """

    # Opt out of pytest's collection by class-name pattern.  The `Test*`
    # prefix is meaningful here (the class loads SHPB *Test* TTLs, not
    # Python test classes), but pytest's default `python_classes = Test*`
    # tried to collect it as a test class and emitted a
    # `PytestCollectionWarning: cannot collect test class because it has
    # an __init__ constructor` on every test run.  This is the official
    # pytest opt-out for the situation; see
    # https://docs.pytest.org/en/stable/example/pythoncollection.html
    # Surfaced 2026-05-18 while writing the test_ttl_loader test pass.
    __test__ = False

    def __init__(self, qudt_manager: "QUDTManager | None" = None, *, ontology_graph: Graph) -> None:
        self._ontology_graph = ontology_graph
        self._graph: Graph | None = None
        self._test_uri: URIRef | None = None
        self._specimen_dir: Path | None = None
        self.raw_file_status: FileStatus = NOT_RECORDED
        self._converter = None
        if qudt_manager is not None:
            from dynamat.ontology.qudt import QUDTConverter
            self._converter = QUDTConverter(qudt_manager)

    def load(self, ttl_path: Path, state: SHPBStateLike) -> bool:
        """
        Parse a test TTL and populate every stage's form data on ``state``.

        Locates the ``dyn:SHPBCompression`` subject, then runs each per-stage
        extractor in wizard order.  On success sets ``state._loaded_from_previous``
        so each page's ``_restore_*`` hook prefers the loaded values over
        re-discovering them, and ``state.loaded_test_ttl`` to *ttl_path*
        (the export page stamps an edit only onto the file it loaded).
        Parse and extraction failures are logged and
        collapsed into a ``False`` return rather than propagating, so a
        malformed TTL cannot abort the wizard.

        Parameters
        ----------
        ttl_path : pathlib.Path
            The test TTL to read.  Its parent directory becomes the root for
            resolving relative data-file references.
        state : SHPBStateLike
            Target object; every populated field is written in place.

        Returns
        -------
        bool
            ``True`` if a ``dyn:SHPBCompression`` instance was found and the
            extractors ran, ``False`` on a parse error or a missing test
            instance.  ``state`` may be partially populated when ``False``.
        """
        try:
            self._graph = Graph()
            self._graph.parse(str(ttl_path), format="turtle")
            self._specimen_dir = ttl_path.parent

            if not self._find_test_uri():
                logger.error("No SHPBCompression instance found in TTL")
                return False

            self._load_test_id(state)
            self._load_raw_data(state)
            self._load_daq_config(state)
            self._load_equipment_form_data(state)
            self._load_detection_form_data(state)
            self._load_segmentation_form_data(state)
            self._load_alignment_form_data(state)
            self._load_trust_card_form_data(state)
            self._load_export_form_data(state)

            state._loaded_from_previous = True
            state.loaded_test_ttl = ttl_path
            logger.info(f"Loaded previous test from {ttl_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to load test TTL: {e}", exc_info=True)
            return False

    # ------------------------------------------------------------------
    # Internal extraction methods
    # ------------------------------------------------------------------

    def _find_test_uri(self) -> bool:
        """Find the SHPBCompression instance URI in the graph."""
        for s in self._graph.subjects(RDF.type, DYN.SHPBCompression):
            self._test_uri = s
            return True
        return False

    def _load_test_id(self, state: SHPBStateLike) -> None:
        """Extract hasTestID → state.test_id."""
        test_id = self._get_literal(self._test_uri, DYN.hasTestID)
        if test_id is not None:
            state.test_id = str(test_id)

    def _load_raw_data(self, state: SHPBStateLike) -> None:
        """Find raw AnalysisFile, load CSV, build column_mapping and gauge_mapping."""
        # Find the raw AnalysisFile (file path containing "raw")
        raw_file_uri = None
        raw_file_path_str = None

        for file_uri in self._graph.subjects(RDF.type, DYN.AnalysisFile):
            fp = self._get_literal(file_uri, DYN.hasFilePath)
            if fp and "raw" in str(fp).lower():
                raw_file_uri = file_uri
                raw_file_path_str = str(fp)
                break

        if not raw_file_path_str:
            logger.warning("No raw AnalysisFile found in TTL")
            return

        # Resolve relative path against specimen directory
        csv_path = self._specimen_dir / raw_file_path_str
        if not csv_path.exists():
            # Try normalizing path separators
            csv_path = self._specimen_dir / raw_file_path_str.replace("\\", "/")
        if not csv_path.exists():
            logger.warning(f"Raw CSV not found at {csv_path}")
            return

        # Load CSV
        self.raw_file_status = check_file(csv_path, self._graph)
        try:
            state.raw_df = pd.read_csv(csv_path)
            state.csv_file_path = csv_path
            state.total_samples = len(state.raw_df)
        except Exception as e:
            logger.warning(f"Failed to load raw CSV: {e}")
            return

        # Build column_mapping and gauge_mapping from RawSignal nodes
        state.column_mapping = {}
        state.gauge_mapping = {}

        for signal_uri in self._graph.subjects(RDF.type, DYN.RawSignal):
            series_type = self._get_object(signal_uri, DYN.hasSeriesType)
            col_name = self._get_literal(signal_uri, DYN.hasColumnName)

            if series_type is None or col_name is None:
                continue

            # Map series type to column_mapping key
            type_local = str(series_type).split("#")[-1]
            key = _SERIES_TYPE_TO_KEY.get(type_local)
            if key:
                state.column_mapping[key] = str(col_name)

            # Extract gauge mapping
            gauge_uri = self._get_object(signal_uri, DYN.measuredBy)
            if gauge_uri and key and key != "time":
                state.gauge_mapping[key] = str(gauge_uri)

            # Extract sampling interval from time signal (normalize to μs)
            if key == "time":
                state.sampling_interval = self._read_sampling_interval_us(
                    signal_uri
                )

        # Build raw file metadata
        if raw_file_uri:
            state.raw_file_metadata = self._extract_properties(raw_file_uri)

    def _load_daq_config(self, state: SHPBStateLike) -> None:
        """Extract per-channel DAQChannelConfig into state.daq_config.

        Reads ``dyn:hasIncidentDAQConfig`` / ``dyn:hasTransmissionDAQConfig``
        links from the test instance, then pulls each channel's
        ``hasADCFullScale`` / ``hasADCBits`` / ``hasTriggerThreshold`` into
        the dict shape ``raw_data_page._save_daq_config`` produces — so
        the page can ``_restore_daq_config`` from the loaded state and the
        export path writes the SHACL-required ``hasADCFullScale`` triples.

        Without this, "Load Previous Test" left ``state.daq_config = None``
        and the DAQChannelConfig instances were silently dropped on
        re-export, tripping the "ADC full-scale range is required for
        signal clipping detection" SHACL violation.
        """
        channel_links = (
            ('incident', DYN.hasIncidentDAQConfig),
            ('transmitted', DYN.hasTransmissionDAQConfig),
        )
        prop_to_key = {
            f"{DYN_NS}hasADCFullScale": 'adc_full_scale',
            f"{DYN_NS}hasADCBits": 'adc_bits',
            f"{DYN_NS}hasTriggerThreshold": 'trigger_threshold',
        }

        daq: dict[str, dict[str, Any]] = {}
        for channel, link_prop in channel_links:
            cfg_uri = next(
                self._graph.objects(self._test_uri, link_prop), None
            )
            if cfg_uri is None:
                continue
            props = self._extract_properties(cfg_uri)
            channel_cfg: dict[str, Any] = {}
            for prop_uri, value in props.items():
                key = prop_to_key.get(prop_uri)
                if key is not None:
                    channel_cfg[key] = value
            if channel_cfg:
                daq[channel] = channel_cfg

        if daq:
            state.daq_config = daq

    def _load_equipment_form_data(self, state: SHPBStateLike) -> None:
        """Extract direct properties of SHPBCompression as equipment form data.

        Excludes sub-instance link predicates, rdf:type and the analysis's
        own determination of a value the form reads
        (:func:`~dynamat.ontology.value_roles.is_own_determination`: the
        striker velocity from the incident pulse; a re-export determines
        it again).
        """
        form_data = {}
        for pred, obj in self._graph.predicate_objects(self._test_uri):
            pred_str = str(pred)

            # Skip rdf:type and sub-instance links
            if pred == RDF.type:
                continue
            if pred_str in _SUB_INSTANCE_PREDICATES:
                continue
            # Skip hasDataSeries, hasPulseDetectionParams links
            if pred_str.startswith(DYN_NS) and any(
                pred_str.endswith(suffix)
                for suffix in ("hasDataSeries", "hasPulseDetectionParams")
            ):
                continue

            # Also skip hasTestID and the export-related fields
            # (they go into their own form data dicts)
            if pred_str in (
                f"{DYN_NS}hasTestID",
                # Retired Tukey vocabulary.  tools/migrations/migrate_drop_tukey.py
                # strips it, but a TTL authored elsewhere or restored
                # from a pre-migration copy can still carry it; skipping
                # keeps the stray triple out of equipment_form_data.
                f"{DYN_NS}hasTukeyAlpha",
                # Legacy validity fields (kept for backward compat with old TTL files)
                f"{DYN_NS}hasTestValidity",
                f"{DYN_NS}hasValidityCriteria",
                f"{DYN_NS}hasValidityNotes",
                f"{DYN_NS}hasValidityOverrideReason",
                f"{DYN_NS}isValidityOverridden",
                # New DQV fields
                f"{DYN_NS}isAssessmentOverridden",
                f"{DYN_NS}hasOverrideReason",
                # Consensus exclusions (export page, 2026-12-10)
                *CONSENSUS_EXCLUSION_FIELDS,
            ):
                continue

            if is_own_determination(self._graph, self._test_uri, obj, pred, self._ontology_graph):
                continue
            form_data[pred_str] = self._python_value(obj)

        if form_data:
            state.equipment_form_data = form_data

    def _load_detection_form_data(self, state: SHPBStateLike) -> None:
        """Extract the 3 PulseDetectionParams into state.detection_form_data.

        Classified by URI suffix, falling back to the pulse's polarity and
        the series it was applied to.  Both routes must cope with values
        stored as **URIs** (``dyn:CompressivePolarity``), not bare strings.

        The operator value pairs
        (:mod:`~dynamat.mechanical.shpb.io.operator_values`): the form
        data's settings (``PULSE_SETTINGS``) are the ones the record
        detected with (the operator's, else the computed one),
        an operator value also lands in ``state.operator_settings``; the windows never
        reach the form data: the computed one goes to
        ``state.computed_windows``, the operator's to
        ``state.user_windows``, the one applied to ``state.pulse_windows``.
        """
        from . import operator_values as OV

        state.detection_form_data = {}
        state.computed_windows = {}
        state.user_windows = {}
        settings = dict(getattr(state, "operator_settings", None) or {})

        for det_uri in self._graph.subjects(RDF.type, DYN.PulseDetectionParams):
            props = self._extract_properties(det_uri)
            key = self._classify_detection(str(det_uri), props)
            if key is None:
                logger.warning(
                    "Could not classify PulseDetectionParams %s — its "
                    "parameters will fall back to defaults", det_uri,
                )
                continue
            for prop in OV.WINDOW_PROPERTIES | set(OV.PULSE_SETTINGS):
                props.pop(prop, None)
            for prop in OV.PULSE_SETTINGS:
                pair = OV.read_setting(self._graph, det_uri, prop)
                if pair.effective is not None:
                    props[prop] = pair.effective
                if pair.user is not None:
                    settings[OV.slot(prop, key)] = pair.user
            windows = OV.read_window(self._graph, det_uri)
            if windows.computed is not None:
                state.computed_windows[key] = windows.computed
            if windows.user is not None:
                state.user_windows[key] = windows.user
            state.detection_form_data[key] = props
        state.operator_settings = settings
        state.pulse_windows = {
            pulse: state.user_windows.get(pulse) or state.computed_windows[pulse]
            for pulse in set(state.user_windows) | set(state.computed_windows)
        }

        missing = {"incident", "transmitted", "reflected"} - set(
            state.detection_form_data
        )
        # Elastic (bar-to-bar) tests legitimately carry no reflected pulse;
        # anything else missing means parameters silently reverting.
        if missing - {"reflected"}:
            logger.warning(
                "Detection parameters missing for %s — these stages will "
                "re-derive rather than restore their saved values",
                ", ".join(sorted(missing)),
            )

    @staticmethod
    def _local_name(value: Any) -> str:
        """Local name of a URI-ish value (``...#CompressivePolarity`` → the tail)."""
        text = str(value or "")
        return text.rsplit("#", 1)[-1].rsplit("/", 1)[-1]

    @classmethod
    def _classify_detection(
        cls, uri_str: str, props: dict[str, Any]
    ) -> str | None:
        """Map one PulseDetectionParams to ``incident`` / ``transmitted`` /
        ``reflected``, or ``None`` when it cannot be placed.

        Suffix match wins.  The fallback keys on polarity *before* the applied
        series, because the reflected pulse is recorded on the **incident**
        bar — matching on the series name alone would file it as incident.
        """
        for suffix in sorted(_DETECT_URI_SUFFIXES, key=len, reverse=True):
            if uri_str.endswith(suffix):
                return _DETECT_URI_SUFFIXES[suffix]

        polarity = cls._local_name(props.get(f"{DYN_NS}hasDetectionPolarity")).lower()
        applied = cls._local_name(props.get(f"{DYN_NS}appliedToSeries")).lower()

        if "transmitted" in applied:
            return "transmitted"
        if "tensile" in polarity:
            return "reflected"
        if "incident" in applied:
            return "incident"
        return None

    def _load_segmentation_form_data(self, state: SHPBStateLike) -> None:
        """Extract SegmentationParams into state.segmentation_form_data.

        Its settings (``SEGMENTATION_SETTINGS``) are the values the record
        applied (the operator's, else the computed one); an operator value
        also lands in ``state.operator_settings``.
        """
        from . import operator_values as OV

        for seg_uri in self._graph.subjects(RDF.type, DYN.SegmentationParams):
            props = self._extract_properties(seg_uri)
            for prop in OV.SEGMENTATION_SETTINGS:
                props.pop(prop, None)
                self._apply_setting(state, props, seg_uri, prop)
            state.segmentation_form_data = props
            break  # Only one expected

    def _apply_setting(self, state: SHPBStateLike, props: dict[str, Any], node: Any, prop: str) -> None:
        """Put one operator value pair's applied value into *props*, the operator's into ``state.operator_settings``."""
        from . import operator_values as OV

        pair = OV.read_setting(self._graph, node, prop)
        if pair.effective is not None:
            props[prop] = pair.effective
        settings = dict(getattr(state, "operator_settings", None) or {})
        settings.pop(prop, None)
        if pair.user is not None:
            settings[prop] = pair.user
        state.operator_settings = settings

    def _load_alignment_form_data(self, state: SHPBStateLike) -> None:
        """Extract the alignment: inputs into ``state.alignment_form_data``, results into ``state.shift_search``.

        The ``dyn:AlignmentParams`` inputs, with the requested box and
        region (:func:`~dynamat.mechanical.shpb.io.shift_search.read_box`;
        a shift set by hand is a pinned box), and the shifts, front index
        and search (:func:`~dynamat.mechanical.shpb.io.shift_search.read_shift_search`),
        in either schema; the deprecated result properties of a legacy
        record never reach the form data.  Copies are kept as
        ``state.loaded_alignment_form_data`` / ``state.loaded_shift_search``
        (``None`` when the record has no alignment): the record's search
        inputs and search, which
        :func:`~dynamat.mechanical.shpb.pipeline.search_mode` compares the
        edited form with to tell a replay from a new search, and
        :func:`~dynamat.mechanical.shpb.pipeline.align_shifts` replays.
        """
        from . import operator_values as OV
        from . import shift_search as SS

        state.loaded_alignment_form_data = None
        state.loaded_shift_search = None
        align_uri = SS.alignment_node(self._graph, self._test_uri)
        if align_uri is None:
            return
        is_elastic = bool(getattr(state, "is_elastic", False)) or SS.is_elastic_test(self._graph, self._test_uri)
        inputs = {k: v for k, v in self._extract_properties(align_uri).items()
                  if k not in SS.NON_INPUT_ALIGNMENT_PROPERTIES and k != OV.FRONT_THRESHOLD}
        self._apply_setting(state, inputs, align_uri, OV.FRONT_THRESHOLD)
        state.alignment_form_data = {**inputs, **SS.read_box(self._graph, self._test_uri, is_elastic=is_elastic)}
        state.loaded_alignment_form_data = dict(state.alignment_form_data)
        state.shift_search = SS.read_shift_search(self._graph, self._test_uri, is_elastic=is_elastic)
        state.loaded_shift_search = state.shift_search

    def _load_trust_card_form_data(self, state: SHPBStateLike) -> None:
        """Extract ScienceTrustCard into state.metrics_form_data.

        For backward compat, also checks for legacy EquilibriumMetrics.
        """
        # New DQV format
        for tc_uri in self._graph.subjects(RDF.type, DYN.ScienceTrustCard):
            state.metrics_form_data = self._extract_properties(tc_uri)
            return
        # Legacy format — load into equilibrium_form_data for old files
        for eq_uri in self._graph.subjects(RDF.type, DYN.EquilibriumMetrics):
            state.equilibrium_form_data = self._extract_properties(eq_uri)
            return

    def _load_export_form_data(self, state: SHPBStateLike) -> None:
        """Extract export metadata into state.export_form_data.

        Handles both new DQV fields and legacy validity fields for backward compat.
        """
        form_data = {}

        test_type = self._get_object(self._test_uri, DYN.hasTestType)
        if test_type:
            form_data[f"{DYN_NS}hasTestType"] = str(test_type)

        # New DQV override fields
        override_flag = self._get_literal(self._test_uri, DYN.isAssessmentOverridden)
        if override_flag is not None:
            form_data[f"{DYN_NS}isAssessmentOverridden"] = bool(override_flag)

        override_reason = self._get_literal(self._test_uri, DYN.hasOverrideReason)
        if override_reason is not None:
            form_data[f"{DYN_NS}hasOverrideReason"] = str(override_reason)

        # Consensus exclusions (export page, 2026-12-10)
        for field in CONSENSUS_EXCLUSION_FIELDS:
            value = self._get_literal(self._test_uri, URIRef(field))
            if value is not None:
                form_data[field] = str(value) if field.endswith("Reason") else bool(value)

        # Legacy validity fields (backward compat with old TTL files)
        if not override_flag:
            old_flag = self._get_literal(self._test_uri, DYN.isValidityOverridden)
            if old_flag is not None:
                form_data[f"{DYN_NS}isAssessmentOverridden"] = bool(old_flag)
            old_reason = self._get_literal(self._test_uri, DYN.hasValidityOverrideReason)
            if old_reason is not None:
                form_data[f"{DYN_NS}hasOverrideReason"] = str(old_reason)

        if form_data:
            state.export_form_data = form_data

    # ------------------------------------------------------------------
    # RDF helpers
    # ------------------------------------------------------------------

    def _extract_properties(self, subject: URIRef) -> dict[str, Any]:
        """Extract all properties of a subject into a URI-keyed dict.

        Skips rdf:type triples.  For QuantityValue/DQV BNodes, returns
        measurement dicts compatible with InstanceWriter patterns.
        Multi-valued predicates (e.g. dqv:hasQualityMeasurement) are
        collected into lists.
        """
        props = {}
        for pred, obj in self._graph.predicate_objects(subject):
            if pred == RDF.type:
                continue
            key = str(pred)
            value = self._python_value(obj)
            if key in props:
                # Convert to list for multi-valued predicates
                existing = props[key]
                if isinstance(existing, list):
                    existing.append(value)
                else:
                    props[key] = [existing, value]
            else:
                props[key] = value
        return props

    def _read_sampling_interval_us(
        self, signal_uri: URIRef
    ) -> float | None:
        """Extract hasSamplingInterval and normalize to microseconds via
        :class:`QUDTConverter`.

        Supports both QuantityValue BNodes (new format) and legacy flat
        literals (assumed to already be in ms for backward compatibility).
        """
        for obj in self._graph.objects(signal_uri, DYN.hasSamplingInterval):
            if is_quantity_value_bnode(self._graph, obj):
                qv = extract_quantity_value_dict(self._graph, obj)
                value = qv.get('value')
                unit = qv.get('unit')
                if value is None or not unit:
                    continue
                if self._converter is None:
                    logger.warning(
                        "TestTTLLoader has no QUDTManager; cannot normalize "
                        "hasSamplingInterval unit — returning raw value"
                    )
                    return float(value)
                try:
                    return self._converter.convert(
                        float(value), str(unit),
                        _SAMPLING_INTERVAL_TARGET_UNIT,
                    )
                except Exception as exc:
                    logger.warning(
                        f"Sampling-interval unit conversion failed "
                        f"({unit} → μs): {exc}"
                    )
                    return float(value)
            if isinstance(obj, Literal):
                # Legacy flat literal — historically stored as ms
                if self._converter is not None:
                    try:
                        return self._converter.convert(
                            float(obj.toPython()),
                            str(UNIT.MilliSEC),
                            _SAMPLING_INTERVAL_TARGET_UNIT,
                        )
                    except Exception as exc:
                        logger.debug(
                            f"Legacy sampling-interval ms→μs conversion "
                            f"failed: {exc}; falling back to literal *1e3"
                        )
                return float(obj.toPython()) * 1e3
        return None

    def _get_literal(self, subject: URIRef, predicate: URIRef) -> Any:
        """Get a single literal value for subject+predicate.

        For QuantityValue BNodes, extracts and returns the numeric value.
        """
        for obj in self._graph.objects(subject, predicate):
            if isinstance(obj, Literal):
                return obj.toPython()
            if is_quantity_value_bnode(self._graph, obj):
                return extract_quantity_value_dict(self._graph, obj).get('value')
        return None

    def _get_object(self, subject: URIRef, predicate: URIRef) -> URIRef | None:
        """Get a single object (URI or Literal) for subject+predicate."""
        for obj in self._graph.objects(subject, predicate):
            return obj
        return None

    def _python_value(self, obj) -> Any:
        """Convert an RDF term to a Python value.

        Handles QuantityValue and DQV BNodes by returning appropriate dicts.
        A ``qudt:QuantityValue`` BNode is read by the shared
        :func:`~dynamat.ontology.query.quantity_helpers.extract_quantity_value_dict`
        into a :class:`~dynamat.ontology.types.QuantityValueDict`
        (``'pattern': 'quantity_value'``, plus any provenance the BNode
        carries), so a re-export through ``add_value_to_graph`` writes
        back what was read.
        """
        if isinstance(obj, Literal):
            return obj.toPython()
        if is_quantity_value_bnode(self._graph, obj):
            return extract_quantity_value_dict(self._graph, obj)
        if self._is_quality_measurement(obj):
            return self._extract_quality_measurement(obj)
        if self._is_quality_annotation(obj):
            return self._extract_quality_annotation(obj)
        return str(obj)

    # -- DQV BNode helpers -------------------------------------------------

    def _is_quality_measurement(self, node) -> bool:
        """Check if an RDF node is a dqv:QualityMeasurement blank node."""
        if not isinstance(node, BNode):
            return False
        return (node, RDF.type, DQV.QualityMeasurement) in self._graph

    def _extract_quality_measurement(self, bnode: BNode) -> dict[str, Any]:
        """Extract dict from a dqv:QualityMeasurement BNode.

        Returns dict compatible with InstanceWriter's quality_measurement pattern.
        """
        result: dict[str, Any] = {'pattern': 'quality_measurement'}

        for obj in self._graph.objects(bnode, DQV.isMeasurementOf):
            result['metric'] = str(obj)
            break

        for obj in self._graph.objects(bnode, DQV.value):
            if isinstance(obj, Literal):
                result['value'] = float(obj.toPython())
            break

        for obj in self._graph.objects(bnode, DQV.computedOn):
            result['computed_on'] = str(obj)
            break

        for obj in self._graph.objects(bnode, QUDT.unit):
            result['unit'] = str(obj)
            break

        for obj in self._graph.objects(bnode, QUDT.standardUncertainty):
            if isinstance(obj, Literal):
                result['uncertainty'] = float(obj.toPython())
            break

        for obj in self._graph.objects(bnode, DYN.windowSpec):
            if isinstance(obj, Literal):
                result['window'] = str(obj)
            break

        return result

    def _is_quality_annotation(self, node) -> bool:
        """Check if an RDF node is a dqv:QualityCertificate blank node."""
        if not isinstance(node, BNode):
            return False
        return (node, RDF.type, DQV.QualityCertificate) in self._graph

    def _extract_quality_annotation(self, bnode: BNode) -> dict[str, Any]:
        """Extract dict from a dqv:QualityCertificate BNode.

        Returns dict compatible with InstanceWriter's quality_annotation pattern.
        """
        result: dict[str, Any] = {'pattern': 'quality_annotation'}

        for obj in self._graph.objects(bnode, OA.hasTarget):
            result['target'] = str(obj)
            break

        for obj in self._graph.objects(bnode, OA.hasBody):
            result['body'] = str(obj)
            break

        for obj in self._graph.objects(bnode, OA.motivatedBy):
            result['motivation'] = str(obj)
            break

        return result
