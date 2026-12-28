"""
Assemble and write an SHPB test record: the wizard's export, without Qt.

Role
----
The single writer of a ``dyn:SHPBCompression`` test bundle.  The
wizard's export page delegates to :func:`write_test_bundle`, and so
does the headless SHPB service, so both write the same graph, through
the same gate, with the same provenance:

1. **Page graphs.**  Each wizard page contributes a partial graph built
   from its form data with validation-time placeholder IDs
   (``dyn:_val_equipment`` for the test, ``dyn:_val_alignment``, ...).
   The builders live here (:func:`raw_data_graph`,
   :func:`equipment_graph`, :func:`detection_graph`,
   :func:`segmentation_graph`, :func:`alignment_graph`,
   :func:`results_graph`, :func:`export_graph`) and the pages call
   them; a headless caller gets all of them from
   :func:`build_page_graphs`.
2. **Merge + rename** (:func:`assemble_test_graph`,
   :func:`rename_instance_ids`): placeholder IDs become production IDs
   (``dyn:DYNML_SS316_0040_SHPBTest``, ``..._alignment``, ...), blank
   nodes untouched.
3. **Bundle** (:func:`write_test_bundle`): raw CSV (canonical columns),
   processed CSV + parquet twin, their ``dyn:AnalysisFile`` metadata with
   the checksum of each file, the bar wave speed the analysis used, the
   measured rise time (and wave speed, elastic), the gauge
   calibration certificate (elastic), the analysis run
   (:func:`add_analysis_run`), the provenance stamps
   (:mod:`dynamat.ontology.provenance`), all staged under
   ``<save_dir>/.staging``; then the ``InputContract`` gate on the
   in-memory graph; on pass the staged tree is promoted, the specimen
   TTL linked (``dyn:hasSHPBCompressionTest``) and the consensus
   trigger run.

A ``stage="setup"`` write is the conditions-only record of the
headless service's setup stage: the test node from the equipment form
data (and gauge links), stamps, the gate with the setup stage shape
(``dyn:SHPBCompressionSetupShape``), the specimen link; no files.

New vs edit is the caller's: ``is_new=False`` keeps the stored
creation stamps of the target TTL and adds modification stamps
(commit d49d8697's rule: only a test loaded through "Load Previous
Test" and written back to that file is an edit; the headless analysis
of a setup record is one too).

The test is the shot and the analysis is a separate activity.  An edit
keeps the stored operator of the test (``dyn:hasUser``, who fired the
shot); whoever analyses it is the ``dyn:hasUser`` of the analysis run.
Each save writes a new run and points the test's ``dyn:hasAnalysis`` at
it.  The processed files are named after their bytes
(:func:`~dynamat.ontology.payload_checksum.processed_file_name`), so a
calibration's link names the version it read.  A version a saved run
read is kept under ``analyses/``
(:mod:`dynamat.ontology.kept_analyses`); the new record describes each of
them, so that link still resolves.  The copies themselves are not touched.

Ontology Terms
--------------
- ``dyn:SHPBCompression`` -- the test
- ``dyn:SHPBAnalysisActivity`` -- the analysis run: ``prov:used`` the raw
  file, ``prov:wasInformedBy`` the test, ``prov:endedAtTime``, its analyst,
  stamps and code; the processed files are ``prov:wasGeneratedBy`` it
- ``dyn:hasAnalysis`` -- test -> its current analysis run
- ``dyn:PulseDetectionParams`` / ``dyn:SegmentationParams`` /
  ``dyn:AlignmentParams`` / ``dyn:DAQChannelConfig`` /
  ``dyn:ScienceTrustCard`` -- sub-instances
- ``dyn:hasIncidentDetectionParams`` / ``dyn:hasTransmittedDetectionParams``
  / ``dyn:hasReflectedDetectionParams`` -- per-pulse links
- ``dyn:RawSignal`` / ``dyn:DataSeries`` / ``dyn:AnalysisFile`` --
  series and files (``dyn:hasFilePath`` relative to the bundle)
- ``dyn:hasChecksum`` / ``dyn:hasChecksumAlgorithm`` -- on each file node
- ``dyn:hasPulseSpeed`` -- the wave speed the strain series were computed
  with, unrounded
- ``dyn:hasPulseRiseTime`` (on the test) / ``dyn:hasEchoSpeed`` (on its
  transmission bar) -- ``dc:source "Computed"`` + ``prov:wasGeneratedBy``
  the test
- ``dyn:hasStrikerVelocity`` (on the test) -- the one its incident pulse
  gives, a ``dyn:DeterminedValue`` stamped the same way, beside the gate
  reading of the equipment form
- ``dyn:isEchoUnusable`` (the transmission bar's catalog entry) -- its tests
  state no echo speed, its elastic tests a ``dyn:hasMeasuredWaveSpeed`` (the
  10 % front speed); any other re-exported record drops a stored one
- ``dyn:isExcludedFromEchoSpeedConsensus`` /
  ``dyn:isExcludedFromRiseTimeConsensus`` /
  ``dyn:hasConsensusExclusionReason`` -- the export page's consensus
  exclusions (:func:`export_graph`), read by :func:`trigger_consensus`
- ``dyn:hasPulseWindow`` / the detection and segmentation settings
  (``operator_values.SETTINGS``) / ``dyn:hasFrontThreshold`` / the shifts -- operator value pairs
  (:mod:`~dynamat.mechanical.shpb.io.operator_values`: the computed value,
  and the operator's beside it when it differs)
- ``dyn:GaugeCalibrationCertificate`` -- elastic tests
- ``dyn:hasUser`` / ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` /
  ``dyn:hasModifiedBy`` / ``dyn:hasModifiedDate`` / ``dyn:hasAppVersion``
- ``dyn:hasSHPBCompressionTest`` -- specimen -> test link
- ``dyn:SHPBCompressionSetupShape`` -- the setup-stage gate

Related Modules
---------------
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.export_page` -- the
  wizard's caller (dialogs, hub push)
- :mod:`dynamat.services.shpb_tests` -- the headless caller
- :mod:`dynamat.mechanical.shpb.io.results_graph_builder` -- the
  windowed / processed series graph
- :mod:`dynamat.mechanical.shpb.io.processed_files` -- the processed
  files' format, shared with the regenerator
- :mod:`dynamat.ontology.payload_checksum` -- the checksums and the
  processed files' names
- :mod:`dynamat.ontology.kept_analyses` -- the versions saved runs read
- :mod:`dynamat.ontology.input_contract` -- the gate
- :mod:`dynamat.ontology.provenance` -- the stamps

Notes
-----
Imports of :mod:`dynamat.ontology`, :mod:`dynamat.gui.parsers` and
:mod:`dynamat.config` are deferred into the functions, as everywhere in
this package: the wizard imports ``io`` during its boot sequence.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rdflib import BNode, Graph, Literal as RDFLiteral, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.file_moves import move_when_free

from . import processed_files
from .record_setup import TEST_PLACEHOLDER

if TYPE_CHECKING:
    from dynamat.gui.parsers import InstanceWriter
    from dynamat.mechanical.shpb.core.bar_echo import EchoSpeed
    from dynamat.ontology.input_contract import ValidationReport
    from dynamat.ontology.manager import OntologyManager

logger = logging.getLogger(__name__)

DYN_NS = "https://dynamat.utep.edu/ontology#"
_DYN = Namespace(DYN_NS)
_PROV = Namespace("http://www.w3.org/ns/prov#")
_DQV = Namespace("http://www.w3.org/ns/dqv#")
_QUDT = Namespace("http://qudt.org/schema/qudt/")

Stage = Literal["setup", "analysis"]

#: Placeholder IDs of the wizard's page graphs (renamed on write).
ALIGNMENT_PLACEHOLDER = "_val_alignment"
#: The shift search's nodes: the activity, its passes (``<prefix>_pass_<n>``)
#: and chosen run, renamed ``<test>_shift_search...`` on write.
SHIFT_SEARCH_PLACEHOLDER = "_val_shift_search"
SEGMENTATION_PLACEHOLDER = "_val_segmentation"
TRUST_CARD_PLACEHOLDER = "_val_trust_card"
DAQ_PLACEHOLDERS = {"incident": "_val_incident_daq", "transmitted": "_val_transmitted_daq"}

#: Test -> per-pulse detection-parameters link.
DETECTION_LINKS = {
    "incident": f"{DYN_NS}hasIncidentDetectionParams",
    "transmitted": f"{DYN_NS}hasTransmittedDetectionParams",
    "reflected": f"{DYN_NS}hasReflectedDetectionParams",
}

# Test properties written by pages other than the equipment page (or
# stamped at export); the equipment page graph leaves them out.
EQUIPMENT_EXCLUDED_PROPERTIES = frozenset({
    "hasAlignmentParams", "hasScienceTrustCard", "hasPulseDetectionParams",
    "hasSegmentationParams", "hasDataSeries", "hasAnalysisFile", "hasAnalysis",
    "hasIncidentStrainGauge", "hasTransmissionStrainGauge", "hasUser",
    # the alignment page's results and search (alignment_graph)
    "hasTransmittedShift", "hasReflectedShift", "hasFrontIndex", "hasShiftSearch",
})


def detection_placeholder(pulse: str) -> str:
    """Placeholder ID of one pulse's ``dyn:PulseDetectionParams``."""
    return f"_val_{pulse}_detection"


def active_pulses(state: Any) -> tuple[str, ...]:
    """``incident, transmitted[, reflected]`` (no reflected pulse on an elastic test)."""
    return ("incident", "transmitted") if state.is_elastic else ("incident", "transmitted", "reflected")


def series_prefix(state: Any) -> str:
    """ID prefix of the raw series and files the raw-data page names.

    The raw-data page runs before the equipment page sets the test ID,
    so it falls back to ``<specimen id>_SHPBTest``, then ``_val``;
    :func:`rename_instance_ids` maps whatever it used to production IDs.
    """
    return state.test_id or (f"{state.specimen_id}_SHPBTest" if state.specimen_id else "_val")


def _new_graph(writer: InstanceWriter) -> Graph:
    from dynamat.gui.parsers import rdf_core

    graph = Graph()
    rdf_core.setup_namespaces(graph, writer.ns_manager)
    return graph


# ============================================================================
# Page graphs
# ============================================================================

def graph_from_form_data(form_data: dict[str, Any], class_uri: str, instance_id: str, **kwargs) -> Graph:
    """:func:`dynamat.gui.parsers.form_graph.graph_from_form_data` (imported lazily)."""
    from dynamat.gui.parsers.form_graph import graph_from_form_data as build

    return build(form_data, class_uri, instance_id, **kwargs)


def raw_data_graph(state: Any, *, writer: InstanceWriter, ontology_manager: OntologyManager) -> Graph:
    """
    The raw-data page's contribution: the raw CSV file, one ``dyn:RawSignal``
    per mapped column, gauge links, DAQ channel configs.

    Sets ``state.raw_series_uris`` (series key -> URI).  The sampling
    interval QV on each series is stamped ``dc:source "Computed"`` and
    ``prov:wasGeneratedBy`` the test placeholder (finding H9).
    """
    from dynamat.ontology.types import COMPUTED_SOURCE
    from .series_config import get_series_metadata

    graph = _new_graph(writer)
    prefix = series_prefix(state)
    file_form = {
        f"{DYN_NS}hasFilePath": str(state.csv_file_path) if state.csv_file_path else "raw_data.csv",
        f"{DYN_NS}hasFileFormat": "csv",
    }
    if state.total_samples is not None:
        file_form[f"{DYN_NS}hasDataPointCount"] = state.total_samples
    if state.raw_df is not None:
        file_form[f"{DYN_NS}hasColumnCount"] = len(state.raw_df.columns)
    raw_file_ref = writer.create_single_instance(graph, file_form, f"{DYN_NS}AnalysisFile", f"{prefix}_raw_csv")

    equipment_node = _DYN[TEST_PLACEHOLDER]
    inc_gauge = state.gauge_mapping.get("incident")
    trs_gauge = state.gauge_mapping.get("transmitted")
    gauges_for = {
        "time": [g for g in (inc_gauge, trs_gauge) if g],
        "incident": [inc_gauge] if inc_gauge else [],
        "transmitted": [trs_gauge] if trs_gauge else [],
    }
    series_metadata = get_series_metadata(ontology_manager)
    interval_us = state.sampling_interval
    for key, column in state.column_mapping.items():
        meta = series_metadata.get(key, {})
        series_form: dict[str, Any] = {
            f"{DYN_NS}hasColumnName": column,
            f"{DYN_NS}hasDataFile": str(raw_file_ref),
        }
        if state.raw_df is not None and column in state.raw_df.columns:
            series_form[f"{DYN_NS}hasColumnIndex"] = list(state.raw_df.columns).index(column)
        for meta_key, local in (("series_type", "hasSeriesType"), ("unit", "hasSeriesUnit"),
                                ("quantity_kind", "hasQuantityKind"), ("legend_name", "hasLegendName")):
            if meta.get(meta_key):
                series_form[f"{DYN_NS}{local}"] = meta[meta_key]
        if state.total_samples is not None:
            series_form[f"{DYN_NS}hasDataPointCount"] = state.total_samples
        if interval_us is not None and interval_us > 0:
            series_form[f"{DYN_NS}hasSamplingInterval"] = {
                'value': float(interval_us),
                'unit': 'http://qudt.org/vocab/unit/MicroSEC',
                'quantity_kind': 'http://qudt.org/vocab/quantitykind/Time',
                'source': COMPUTED_SOURCE,
                'activity': str(equipment_node),
            }
        else:
            logger.warning("No sampling interval available; the gate will flag hasSamplingInterval")
        gauges = gauges_for.get(key, [])
        if gauges:
            series_form[f"{DYN_NS}measuredBy"] = gauges if len(gauges) > 1 else gauges[0]
        series_ref = writer.create_single_instance(graph, series_form, f"{DYN_NS}RawSignal", f"{prefix}_{key}")
        graph.add((series_ref, RDF.type, _DYN.DataSeries))
        state.raw_series_uris[key] = str(series_ref)
        if meta.get('series_type'):
            graph.add((URIRef(meta['series_type']), RDF.type, _DYN.SeriesType))
        for gauge in gauges:
            graph.add((URIRef(gauge), RDF.type, _DYN.StrainGauge))
            graph.add((URIRef(gauge), RDF.type, _DYN.MeasurementEquipment))

    _add_gauge_links(graph, state)

    daq = state.daq_config or {}
    for channel, link in (("incident", _DYN.hasIncidentDAQConfig),
                          ("transmitted", _DYN.hasTransmissionDAQConfig)):
        cfg = daq.get(channel) or {}
        daq_form: dict[str, Any] = {}
        for key, local in (("adc_full_scale", "hasADCFullScale"), ("adc_bits", "hasADCBits"),
                           ("trigger_threshold", "hasTriggerThreshold")):
            if cfg.get(key) is not None:
                daq_form[f"{DYN_NS}{local}"] = cfg[key]
        if daq_form:
            daq_ref = writer.create_single_instance(
                graph, daq_form, f"{DYN_NS}DAQChannelConfig", DAQ_PLACEHOLDERS[channel])
            graph.add((equipment_node, link, daq_ref))
    return graph


def _add_gauge_links(graph: Graph, state: Any) -> None:
    equipment_node = _DYN[TEST_PLACEHOLDER]
    for channel, link in (("incident", _DYN.hasIncidentStrainGauge),
                          ("transmitted", _DYN.hasTransmissionStrainGauge)):
        gauge = (state.gauge_mapping or {}).get(channel)
        if gauge:
            graph.add((equipment_node, link, URIRef(gauge)))
            graph.add((URIRef(gauge), RDF.type, _DYN.StrainGauge))


def gauge_links_graph(state: Any, *, writer: InstanceWriter) -> Graph:
    """Only the test's strain-gauge links (the setup stage has no raw data yet)."""
    graph = _new_graph(writer)
    _add_gauge_links(graph, state)
    return graph


def equipment_graph(
    state: Any, *, writer: InstanceWriter, ontology_manager: OntologyManager, user: str | None = None,
) -> Graph | None:
    """
    The equipment page's contribution: the test node from ``equipment_form_data``.

    Fields other pages own (:data:`EQUIPMENT_EXCLUDED_PROPERTIES`) are
    left out; ``dyn:hasUser`` is *user* when given (the writer
    re-stamps it at write time anyway).
    """
    if not state.equipment_form_data:
        return None
    extra = [(_DYN[TEST_PLACEHOLDER], _DYN.hasUser, URIRef(user))] if user else []
    return graph_from_form_data(
        state.equipment_form_data, f"{DYN_NS}SHPBCompression", TEST_PLACEHOLDER,
        writer=writer, ontology_manager=ontology_manager,
        exclude_properties=EQUIPMENT_EXCLUDED_PROPERTIES, extra_triples=extra,
        skip_range_types={"performedOn", "hasUser"},
    )


def detection_graph(state: Any, *, writer: InstanceWriter) -> Graph:
    """
    The detection page's contribution: one ``dyn:PulseDetectionParams`` per pulse.

    A form without ``dyn:appliedToSeries`` gets the raw series its pulse
    was detected on (the reflected pulse: the incident bar's), as the
    detection page injects it.  Each pulse's numeric settings
    (:data:`~dynamat.mechanical.shpb.io.operator_values.PULSE_SETTINGS`)
    and window are operator value pairs
    (:mod:`~dynamat.mechanical.shpb.io.operator_values`): the computed
    settings (:func:`~dynamat.mechanical.shpb.pipeline.computed_settings`)
    and the form's when they differ (a setting other than the pulse points
    and k-trials that the form data lacks is not written: the detection ran
    without it, and the default would say otherwise); the computed window
    (``state.computed_windows``) and the one used (``state.pulse_windows``)
    when it differs.  Window fields left in the form data (a legacy
    record's) are never written.
    """
    from dynamat.gui.parsers import rdf_core

    from ..pipeline import computed_settings
    from . import operator_values as OV

    graph = _new_graph(writer)
    range_types = {
        "hasDetectionPolarity": _DYN.PolarityType,
        "hasSelectionMetric": _DYN.DetectionMetric,
        "appliedToSeries": _DYN.DataSeries,
    }
    pulses = active_pulses(state)
    ontology = getattr(writer, "ontology", None)
    computed = computed_settings(state, ontology, pulses)
    test_node = rdf_core.create_instance_uri(TEST_PLACEHOLDER, writer.ns_manager)
    computed_windows = getattr(state, "computed_windows", None) or {}
    for pulse in pulses:
        form_data = dict(state.detection_form_data.get(pulse) or {})
        if not form_data:
            continue
        effective = {prop: OV.setting_from_form(form_data.pop(prop, None)) for prop in OV.PULSE_SETTINGS}
        for prop in OV.WINDOW_PROPERTIES:
            form_data.pop(prop, None)
        applied = f"{DYN_NS}appliedToSeries"
        if not form_data.get(applied):
            series_key = "incident" if pulse == "reflected" else pulse
            uri = state.raw_series_uris.get(series_key)
            if uri:
                form_data[applied] = uri
        node = writer.create_single_instance(graph, form_data, f"{DYN_NS}PulseDetectionParams",
                                             detection_placeholder(pulse))
        for prop in OV.PULSE_SETTINGS:
            if effective[prop] is None and prop not in (OV.PULSE_POINTS, OV.K_TRIALS):
                continue
            OV.add_setting(graph, node, prop, computed=computed[OV.slot(prop, pulse)],
                           effective=effective[prop], generated_by=test_node,
                           ontology_graph=getattr(ontology, "graph", None), ns_manager=writer.ns_manager)
        OV.add_window(graph, node, computed=computed_windows.get(pulse),
                      effective=(getattr(state, "pulse_windows", None) or {}).get(pulse), generated_by=test_node)
        for name, range_class in range_types.items():
            value = form_data.get(f"{DYN_NS}{name}")
            if value and isinstance(value, str):
                graph.add((rdf_core.resolve_uri(value, writer.ns_manager), RDF.type, range_class))
    return graph


def segmentation_graph(state: Any, *, writer: InstanceWriter, ontology_manager: OntologyManager) -> Graph | None:
    """
    The segmentation page's contribution: the ``dyn:SegmentationParams`` instance.

    ``dyn:hasSegmentPoints``, ``dyn:hasSegmentThreshold`` and
    ``dyn:hasSegmentSignTolerance`` are operator value pairs
    (:mod:`~dynamat.mechanical.shpb.io.operator_values`): the computed
    value (:func:`~dynamat.mechanical.shpb.pipeline.computed_settings`)
    and the one used (the length:
    :func:`~dynamat.mechanical.shpb.pipeline.segment_points`) when it
    differs.  A form without a threshold or tolerance was segmented with
    0.01 / 0.0, the computed values.
    """
    from dynamat.gui.parsers import rdf_core

    from ..pipeline import computed_settings, segment_points
    from . import operator_values as OV

    if not state.segmentation_form_data:
        return None
    form = {k: v for k, v in state.segmentation_form_data.items() if k not in OV.SEGMENTATION_SETTINGS}
    graph = graph_from_form_data(form, f"{DYN_NS}SegmentationParams",
                                 SEGMENTATION_PLACEHOLDER, writer=writer, ontology_manager=ontology_manager)
    ns = writer.ns_manager
    node = rdf_core.create_instance_uri(SEGMENTATION_PLACEHOLDER, ns)
    graph.add((node, RDF.type, _DYN.SegmentationParams))
    computed = computed_settings(state, ontology_manager, active_pulses(state))
    for prop in OV.SEGMENTATION_SETTINGS:
        effective = (segment_points(state) if prop == OV.SEGMENT_POINTS
                     else OV.setting_from_form(state.segmentation_form_data.get(prop)))
        OV.add_setting(graph, node, prop, computed=computed[prop], effective=effective,
                       generated_by=rdf_core.create_instance_uri(TEST_PLACEHOLDER, ns),
                       ontology_graph=ontology_manager.graph, ns_manager=ns)
    return graph


def alignment_graph(state: Any, *, writer: InstanceWriter, ontology_manager: OntologyManager) -> Graph | None:
    """
    The alignment page's contribution: the inputs, the shift search and its results.

    The ``dyn:AlignmentParams`` instance from ``state.alignment_form_data``
    (the inputs: weights, k-linear, the t = 0 threshold, the centred
    segment length, the operator's response end
    ``dyn:hasResponseEndIndex`` when one is set on a specimen test) and, through
    :func:`~dynamat.mechanical.shpb.io.shift_search.add_alignment_triples`,
    its requested box and region, the shifts and front index on the test
    (placeholder ``dyn:_val_equipment``), and the
    ``dyn:ShiftSearchActivity`` with its passes and chosen run from
    ``state.shift_search`` (placeholders :data:`SHIFT_SEARCH_PLACEHOLDER`).
    The activity's operator and stamps are the writer's
    (:func:`write_test_bundle`).  ``dyn:hasFrontThreshold`` and the
    shifts are operator value pairs
    (:mod:`~dynamat.mechanical.shpb.io.operator_values`): the computed
    threshold (:func:`~dynamat.mechanical.shpb.pipeline.computed_settings`)
    and the form's when it differs; the search's shifts and the
    operator's over them.
    """
    from dynamat.gui.parsers import rdf_core

    from ..pipeline import computed_settings, response_end
    from . import operator_values as OV
    from . import response_end as RE
    from . import shift_search as SS

    if not state.alignment_form_data:
        return None
    inputs = {k: v for k, v in state.alignment_form_data.items()
              if k not in SS.NON_INPUT_ALIGNMENT_PROPERTIES and k not in (OV.FRONT_THRESHOLD, RE.RESPONSE_END)}
    end = response_end(state)   # none on an elastic test, nor a 0 ("full segment")
    if end is not None:
        inputs[RE.RESPONSE_END] = end
    graph = graph_from_form_data(inputs, f"{DYN_NS}AlignmentParams",
                                 ALIGNMENT_PLACEHOLDER, writer=writer, ontology_manager=ontology_manager)
    ns = writer.ns_manager
    align_node = rdf_core.create_instance_uri(ALIGNMENT_PLACEHOLDER, ns)
    graph.add((align_node, RDF.type, _DYN.AlignmentParams))
    OV.add_setting(graph, align_node, OV.FRONT_THRESHOLD,
                   computed=computed_settings(state, ontology_manager, active_pulses(state))[OV.FRONT_THRESHOLD],
                   effective=OV.setting_from_form(state.alignment_form_data.get(OV.FRONT_THRESHOLD)),
                   generated_by=rdf_core.create_instance_uri(TEST_PLACEHOLDER, ns),
                   ontology_graph=ontology_manager.graph, ns_manager=ns)
    SS.add_alignment_triples(
        graph, test_node=rdf_core.create_instance_uri(TEST_PLACEHOLDER, ns),
        align_node=rdf_core.create_instance_uri(ALIGNMENT_PLACEHOLDER, ns),
        form=state.alignment_form_data, search=getattr(state, "shift_search", None),
        is_elastic=bool(state.is_elastic),
        names={"activity": _DYN[SHIFT_SEARCH_PLACEHOLDER], "pass": _DYN[f"{SHIFT_SEARCH_PLACEHOLDER}_pass"],
               "run": _DYN[f"{SHIFT_SEARCH_PLACEHOLDER}_run"]},
        ontology_graph=ontology_manager.graph, ns_manager=ns,
    )
    return graph


def results_graph(state: Any, *, writer: InstanceWriter, ontology_manager: OntologyManager) -> Graph | None:
    """
    The results page's contribution: the trust card plus the windowed and
    processed series and the processed file.

    Sets ``state.processed_file_uri`` / ``windowed_series_uris`` /
    ``processed_series_uris``.
    """
    from .results_graph_builder import build_series_graph

    if not state.metrics_form_data:
        return None
    card = graph_from_form_data(state.metrics_form_data, f"{DYN_NS}ScienceTrustCard",
                                TRUST_CARD_PLACEHOLDER, writer=writer, ontology_manager=ontology_manager)
    if state.calculation_results:
        series, file_uri, windowed, processed = build_series_graph(
            results=state.calculation_results, test_id=series_prefix(state),
            is_elastic=state.is_elastic, gauge_mapping=state.gauge_mapping,
            raw_series_uris=state.raw_series_uris, instance_writer=writer,
        )
        state.processed_file_uri = file_uri
        state.windowed_series_uris.update(windowed)
        state.processed_series_uris.update(processed)
        for triple in series:
            card.add(triple)
    return card


def export_graph(
    state: Any, *, writer: InstanceWriter, export_data: dict[str, Any] | None = None,
    timestamp: str | None = None, page_keys: set[str] | None = None,
) -> Graph:
    """
    The export page's contribution: consensus exclusions, analysis timestamp
    and the test's links to its sub-instances, series and files.

    Parameters
    ----------
    state : object
        The analysis state.
    writer : InstanceWriter
        The writer.
    export_data : dict or None, optional
        The consensus exclusions and their reason; defaults to
        ``state.export_form_data``.
    timestamp : str or None, optional
        ISO ``dyn:hasAnalysisTimestamp``; defaults to now.
    page_keys : set of str or None, optional
        Pages that contributed a graph (links are added only to their
        sub-instances); ``None`` assumes every page that has data.
    """
    from dynamat.gui.parsers import rdf_core

    ns = writer.ns_manager
    graph = _new_graph(writer)
    test_node = rdf_core.create_instance_uri(TEST_PLACEHOLDER, ns)
    data = state.export_form_data if export_data is None else export_data
    for uri, value in (data or {}).items():
        if value is None or value == "":
            continue
        prop = rdf_core.resolve_uri(uri, ns)
        for item in (value if isinstance(value, list) else [value]):
            if item is not None and item != "":
                graph.add((test_node, prop, rdf_core.convert_to_rdf_value(item, ns)))
    graph.add((test_node, _DYN.hasAnalysisTimestamp,
               rdf_core.convert_to_rdf_value(timestamp or datetime.now().isoformat(), ns)))

    def has(key: str, attribute: str | None) -> bool:
        """The page contributed (given *page_keys*), else the state has its data."""
        if page_keys is not None:
            return key in page_keys
        return attribute is None or bool(getattr(state, attribute, None))

    if getattr(state, "metrics_form_data", None) and has("results", None):
        graph.add((test_node, _DYN.hasScienceTrustCard, rdf_core.create_instance_uri(TRUST_CARD_PLACEHOLDER, ns)))
    if has("alignment", "alignment_form_data"):
        graph.add((test_node, _DYN.hasAlignmentParams, rdf_core.create_instance_uri(ALIGNMENT_PLACEHOLDER, ns)))
    if has("segmentation", "segmentation_form_data"):
        graph.add((test_node, _DYN.hasSegmentationParams,
                   rdf_core.create_instance_uri(SEGMENTATION_PLACEHOLDER, ns)))
    if has("pulse_detection", "detection_form_data"):
        for pulse in active_pulses(state):
            graph.add((test_node, URIRef(DETECTION_LINKS[pulse]),
                       rdf_core.create_instance_uri(detection_placeholder(pulse), ns)))
    for uris in (state.raw_series_uris, state.windowed_series_uris, state.processed_series_uris):
        for uri in uris.values():
            graph.add((test_node, _DYN.hasDataSeries, URIRef(uri)))
    raw_file = raw_file_uri(state)
    if raw_file is not None and has("raw_data", None):
        graph.add((test_node, _DYN.hasAnalysisFile, raw_file))
    if state.processed_file_uri:
        graph.add((test_node, _DYN.hasAnalysisFile, URIRef(state.processed_file_uri)))
    return graph


def raw_file_uri(state: Any) -> URIRef | None:
    """The raw CSV's ``dyn:AnalysisFile`` URI, with the prefix the raw series were named with."""
    sample = next(iter(state.raw_series_uris.values()), None)
    return URIRef(f"{sample.rsplit('_', 1)[0]}_raw_csv") if sample else None


def build_page_graphs(
    state: Any,
    *,
    writer: InstanceWriter,
    ontology_manager: OntologyManager,
    user: str | None = None,
    export_data: dict[str, Any] | None = None,
    stage: Stage = "analysis",
) -> dict[str, Graph]:
    """
    Every page graph of the record, in the order the wizard records them.

    Parameters
    ----------
    state : object
        The analysis state.
    writer : InstanceWriter
        The writer.
    ontology_manager : OntologyManager
        Ontology.
    user : str or None, optional
        ``dyn:hasUser`` on the equipment graph.
    export_data : dict or None, optional
        Consensus exclusions / reason for the export graph.
    stage : {"analysis", "setup"}, optional
        ``"setup"``: the equipment graph and the gauge links only.

    Returns
    -------
    dict of str to rdflib.Graph
        Keyed like ``state.page_graphs`` (``raw_data``, ``equipment``,
        ``pulse_detection``, ``segmentation``, ``alignment``,
        ``results``, ``export``); pages with nothing to say are absent.
    """
    graphs: dict[str, Graph | None] = {}
    if stage == "setup":
        graphs["equipment"] = equipment_graph(state, writer=writer, ontology_manager=ontology_manager, user=user)
        graphs["gauges"] = gauge_links_graph(state, writer=writer)
        return {k: g for k, g in graphs.items() if g is not None and len(g)}
    graphs["raw_data"] = raw_data_graph(state, writer=writer, ontology_manager=ontology_manager)
    graphs["equipment"] = equipment_graph(state, writer=writer, ontology_manager=ontology_manager, user=user)
    graphs["pulse_detection"] = detection_graph(state, writer=writer)
    graphs["segmentation"] = segmentation_graph(state, writer=writer, ontology_manager=ontology_manager)
    graphs["alignment"] = alignment_graph(state, writer=writer, ontology_manager=ontology_manager)
    graphs["results"] = results_graph(state, writer=writer, ontology_manager=ontology_manager)
    present = {k for k, g in graphs.items() if g is not None}
    graphs["export"] = export_graph(state, writer=writer, export_data=export_data, page_keys=present)
    return {k: g for k, g in graphs.items() if g is not None}


# ============================================================================
# Merge + rename
# ============================================================================

def rename_instance_ids(graph: Graph, state: Any, ns_manager: Any) -> Graph:
    """
    Rename validation-time placeholder IDs to production IDs.

    ``dyn:_val_equipment`` -> ``dyn:<test id>``; ``_val_alignment`` /
    ``_val_segmentation`` / ``_val_trust_card`` / the DAQ and detection
    placeholders -> ``<test id>_<role>``; the shift search's
    ``_val_shift_search...`` -> ``<test id>_shift_search...``; raw series, raw CSV, windowed
    and processed series and the processed CSV by the URIs the state
    recorded (the raw-data page may have used a ``_val`` prefix, before
    the test ID existed).  Blank-node subjects stay blank nodes.  The
    processed CSV gets its final name, with its version, when the file is
    written (:func:`_stage_files`).

    Parameters
    ----------
    graph : rdflib.Graph
        The merged page graphs.
    state : object
        Supplies ``test_id``, ``is_elastic`` and the recorded URIs.
    ns_manager : NamespaceManager
        Prefix bindings for the result.

    Returns
    -------
    rdflib.Graph
    """
    from dynamat.gui.parsers import rdf_core

    clean = state.test_id.replace('-', '_')
    replacements = {
        str(_DYN[TEST_PLACEHOLDER]): str(_DYN[clean]),
        str(_DYN[ALIGNMENT_PLACEHOLDER]): str(_DYN[f"{clean}_alignment"]),
        str(_DYN[TRUST_CARD_PLACEHOLDER]): str(_DYN[f"{clean}_trust_card"]),
        str(_DYN[SEGMENTATION_PLACEHOLDER]): str(_DYN[f"{clean}_segmentation"]),
        str(_DYN[DAQ_PLACEHOLDERS["incident"]]): str(_DYN[f"{clean}_incident_daq"]),
        str(_DYN[DAQ_PLACEHOLDERS["transmitted"]]): str(_DYN[f"{clean}_transmitted_daq"]),
    }
    for pulse in active_pulses(state):
        replacements[str(_DYN[detection_placeholder(pulse)])] = str(_DYN[f"{clean}_{pulse}_detect"])
    for key in ("time", "incident", "transmitted"):
        old = state.raw_series_uris.get(key)
        if old:
            replacements[old] = str(_DYN[f"{clean}_{key}"])
    raw_file = raw_file_uri(state)
    if raw_file is not None:
        replacements[str(raw_file)] = str(_DYN[f"{clean}_raw_csv"])
    for key, uri in state.windowed_series_uris.items():
        replacements[uri] = str(_DYN[f"{clean}_{key}"])
    for key, uri in state.processed_series_uris.items():
        replacements[uri] = str(_DYN[f"{clean}_{key}"])
    if state.processed_file_uri:
        replacements[state.processed_file_uri] = str(_DYN[f"{clean}_processed_csv"])

    search_prefix = str(_DYN[SHIFT_SEARCH_PLACEHOLDER])
    for node in set(graph.subjects()) | set(graph.objects()):
        if isinstance(node, URIRef) and str(node).startswith(search_prefix):
            replacements[str(node)] = str(_DYN[f"{clean}_shift_search"]) + str(node)[len(search_prefix):]

    final = Graph()
    rdf_core.setup_namespaces(final, ns_manager)
    for s, p, o in graph:
        new_s = URIRef(replacements.get(str(s), str(s))) if isinstance(s, URIRef) else s
        new_o = URIRef(replacements[str(o)]) if isinstance(o, URIRef) and str(o) in replacements else o
        final.add((new_s, p, new_o))
    return final


def assemble_test_graph(
    state: Any,
    *,
    ontology_manager: OntologyManager,
    writer: InstanceWriter | None = None,
    user: str | None = None,
    export_data: dict[str, Any] | None = None,
    stage: Stage = "analysis",
    page_graphs: dict[str, Graph] | None = None,
) -> Graph:
    """
    The record's graph before files and stamps: page graphs merged and renamed.

    Parameters
    ----------
    state : object
        The analysis state (``test_id`` set).
    ontology_manager : OntologyManager
        Ontology.
    writer : InstanceWriter or None, optional
        Built from *ontology_manager* when ``None``.
    user, export_data, stage
        As :func:`build_page_graphs`.
    page_graphs : dict or None, optional
        Page graphs already built (the wizard's ``state.page_graphs``);
        ``None`` builds them with :func:`build_page_graphs`.

    Returns
    -------
    rdflib.Graph
    """
    from dynamat.gui.parsers import InstanceWriter, rdf_core

    writer = writer or InstanceWriter(ontology_manager)
    if page_graphs is None:
        page_graphs = build_page_graphs(state, writer=writer, ontology_manager=ontology_manager,
                                        user=user, export_data=export_data, stage=stage)
    merged = Graph()
    rdf_core.setup_namespaces(merged, writer.ns_manager)
    for graph in page_graphs.values():
        for triple in graph:
            merged.add(triple)
    if not state.test_id:
        return merged
    return rename_instance_ids(merged, state, writer.ns_manager)


# ============================================================================
# Additions at write time
# ============================================================================

def set_pulse_speed(
    final: Graph, test_node: URIRef, state: Any, *, ontology_manager: OntologyManager, ns_manager: Any,
) -> None:
    """
    Set ``dyn:hasPulseSpeed`` to the bar wave speed the analysis used, unrounded.

    The form rules fill the property from the same catalog value, rounded
    for display (4947.171 for 4947.171459...).  The strain, strain-rate and
    face-velocity series scale with it, so the exact number is what lets
    :mod:`dynamat.mechanical.shpb.regenerate` rebuild the processed files
    after the catalog value has moved on.

    Parameters
    ----------
    final : rdflib.Graph
        The test's graph; mutated.
    test_node : URIRef
        The test.
    state : SHPB analysis state
        Its ``equipment_properties`` hold the incident bar the calculator used.
    ontology_manager : OntologyManager
        Supplies the property's unit and kind.
    ns_manager : NamespaceManager
        Namespace registry.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.query import extract_numeric_value
    from dynamat.ontology.types import COMPUTED_SOURCE

    bar = (state.equipment_properties or {}).get('incident_bar', {})
    speed = extract_numeric_value(bar.get('wave_speed'))
    if not speed:
        return
    qv = {'value': float(speed), 'unit': 'unit:M-PER-SEC', 'quantity_kind': 'qkdv:Velocity',
          'source': COMPUTED_SOURCE, 'activity': str(test_node)}
    if bar.get('wave_speed_unc'):
        qv['uncertainty'] = bar['wave_speed_unc']
    for rounded in list(final.objects(test_node, _DYN.hasPulseSpeed)):
        final.remove((test_node, _DYN.hasPulseSpeed, rounded))
        final.remove((rounded, None, None))
    node = rdf_core.create_quantity_value(
        final, qv, property_uri=f"{DYN_NS}hasPulseSpeed",
        ontology_graph=ontology_manager.graph, ns_manager=ns_manager)
    final.add((test_node, _DYN.hasPulseSpeed, node))


def _pulse_speed_values(final: Graph, test_node: URIRef) -> list[RDFLiteral]:
    """The number of ``dyn:hasPulseSpeed``, which the record keeps in full."""
    return [value for node in final.objects(test_node, _DYN.hasPulseSpeed)
            for value in final.objects(node, _QUDT.numericValue)]


def add_measured_pulse_properties(
    final: Graph, test_node: URIRef, state: Any, *, ontology_manager: OntologyManager, ns_manager: Any,
) -> None:
    """
    Attach ``dyn:hasPulseRiseTime`` to the test, the striker velocity its
    incident pulse gives and its measurement of the transmission bar's wave
    speed, replacing any value already there.

    The rise time is the DSI metric's ``rise_time_s`` (incident 10-85 %),
    with the sampling interval as its uncertainty; the velocity is
    :func:`add_striker_velocity`'s, the bar's speed its echo speed
    (:func:`add_echo_speed`), both on every test.  Every QV carries
    ``dc:source "Computed"`` and ``prov:wasGeneratedBy`` the test.

    A front-based ``dyn:hasMeasuredWaveSpeed`` the page graphs carry from
    the stored record is always dropped: it was computed on the windows
    this export may have changed.  An elastic test on a bar whose echo is
    unusable (``dyn:isEchoUnusable``) gets a new one
    (:func:`add_front_wave_speed`); no other test does since 2026-12-10.
    Acceptance check 2 shows the front lag of every elastic test.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.types import COMPUTED_SOURCE

    activity = str(test_node)
    dsi = state.get_metric('DSI') if state.has_metrics() else None
    if dsi is not None and not dsi.skipped and dsi.context:
        rise_time_s = dsi.context.get('rise_time_s')
        if rise_time_s is not None and rise_time_s > 0:
            qv = {'value': rise_time_s * 1e6, 'unit': 'unit:MicroSEC', 'quantity_kind': 'qkdv:Time',
                  'source': COMPUTED_SOURCE, 'activity': activity}
            dt_us = state.sampling_interval or 0
            if dt_us > 0:
                qv['uncertainty'] = dt_us
            node = rdf_core.create_quantity_value(
                final, qv, property_uri=f"{DYN_NS}hasPulseRiseTime",
                ontology_graph=ontology_manager.graph, ns_manager=ns_manager)
            _remove_values(final, test_node, _DYN.hasPulseRiseTime)
            final.add((test_node, _DYN.hasPulseRiseTime, node))

    add_striker_velocity(final, test_node, state, ontology_manager=ontology_manager, ns_manager=ns_manager)
    _remove_values(final, test_node, _DYN.hasMeasuredWaveSpeed)
    add_echo_speed(final, test_node, state, ontology_manager=ontology_manager, ns_manager=ns_manager)
    if state.is_elastic and _echo_unusable(state, ontology_manager):
        add_front_wave_speed(final, test_node, state, ontology_manager=ontology_manager, ns_manager=ns_manager)


def measure_striker_velocity(state: Any) -> tuple[float, float | None]:
    """
    The striker velocity *state*'s incident pulse gives, and its uncertainty, m/s.

    ``V = 2 c strain / share`` from the plateau of the analysed incident
    pulse (:mod:`dynamat.mechanical.shpb.core.incident_pulse`), read whole
    (past the operator's response end too: that end is the specimen's).
    The wave speed is the incident bar's; the share is two thirds when the
    momentum trap is closed at impact.  The uncertainty is the analysis's
    for bar velocities (wave speed and gauge calibration), ``None`` when
    the analysis has none.

    Returns
    -------
    tuple of (float, float or None)

    Raises
    ------
    ValueError
        No analysed incident pulse, a pulse without a plateau, no bar wave
        speed, or a striker of another material or diameter than the
        incident bar (the pulse is then not half the striker's velocity).
    """
    from dynamat.mechanical.shpb.core.incident_pulse import (
        measure_incident_pulse, striker_velocity, trap_share,
    )

    results = getattr(state, "calculation_results_si", None) or {}
    time, strain = results.get("time_windowed"), results.get("incident_windowed")
    if time is None or strain is None:
        raise ValueError("no analysed incident pulse")
    equipment = state.equipment_properties or {}
    bar, striker = equipment.get("incident_bar") or {}, equipment.get("striker_bar") or {}
    if not bar.get("wave_speed"):
        raise ValueError("no incident bar wave speed")
    unlike = [name for name, key in (("material", "material_uri"), ("diameter", "diameter"))
              if not bar.get(key) or bar[key] != striker.get(key)]
    if unlike:
        raise ValueError(f"the striker and the incident bar are not of one known {' and '.join(unlike)}")
    pulse = measure_incident_pulse(time, strain)
    if pulse is None:
        raise ValueError("the incident pulse has no plateau")
    trap = (state.equipment_form_data or {}).get(f"{DYN_NS}hasMomentumTrap")
    velocity = striker_velocity(pulse.strain, bar["wave_speed"], trap_share(trap))
    relative = results.get("relative_uncertainty_velocity")
    return velocity, velocity * float(relative) if relative else None


def add_striker_velocity(
    final: Graph, test_node: URIRef, state: Any, *, ontology_manager: OntologyManager, ns_manager: Any,
) -> None:
    """
    State the striker velocity the test's incident pulse gives, beside the gate reading.

    A second ``dyn:hasStrikerVelocity`` of the test
    (:func:`measure_striker_velocity`), ``dc:source "Computed"`` (typed
    ``dyn:DeterminedValue``) and ``prov:wasGeneratedBy`` the test.  One the
    test stated before is replaced; the reading the equipment form holds
    is not touched.  A velocity that cannot be determined is logged and
    leaves the reading alone: it never blocks the export.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.types import COMPUTED_SOURCE

    for node in list(final.objects(test_node, _DYN.hasStrikerVelocity)):
        if final.value(node, _PROV.wasGeneratedBy) == test_node:
            final.remove((test_node, _DYN.hasStrikerVelocity, node))
            rdf_core.remove_bnode_tree(final, node)
    try:
        velocity, uncertainty = measure_striker_velocity(state)
    except ValueError as exc:
        logger.info("Striker velocity not determined from the incident pulse: %s", exc)
        return
    qv = {'value': velocity, 'unit': 'unit:M-PER-SEC', 'quantity_kind': 'qkdv:Velocity',
          'source': COMPUTED_SOURCE, 'activity': str(test_node)}
    if uncertainty is not None:
        qv['uncertainty'] = uncertainty
    node = rdf_core.create_quantity_value(
        final, qv, property_uri=f"{DYN_NS}hasStrikerVelocity",
        ontology_graph=ontology_manager.graph, ns_manager=ns_manager)
    final.add((test_node, _DYN.hasStrikerVelocity, node))
    logger.info("Striker velocity %.2f m/s from the incident pulse", velocity)


def _echo_unusable(state: Any, ontology_manager: OntologyManager) -> bool:
    """Whether the catalog says *state*'s transmission bar has no usable echo (``dyn:isEchoUnusable``)."""
    from dynamat.ontology.consensus import is_echo_unusable

    bar = (state.equipment_form_data or {}).get(f"{DYN_NS}hasTransmissionBar")
    return bool(bar) and is_echo_unusable(ontology_manager.graph, URIRef(str(bar)))


def add_front_wave_speed(
    final: Graph, test_node: URIRef, state: Any, *, ontology_manager: OntologyManager, ns_manager: Any,
) -> None:
    """
    Attach an elastic test's ``dyn:hasMeasuredWaveSpeed``: the 10 % front speed.

    ``(d_inc + d_trs) / lag``, from the incident / transmitted arrivals
    read on their segments (``state.segmented_pulses`` /
    ``state.segment_raw_starts``; the measurement acceptance check 2
    shows) and the gauge distances.  The uncertainty is stored only when
    both gauges' distances have one.  A missing distance or segment, or a
    transmitted front that does not follow the incident one, is logged
    and leaves the test without a value: it never blocks the export.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.mechanical.shpb.core.pulse_characteristics import calculate_measured_wave_speed
    from dynamat.ontology.types import COMPUTED_SOURCE

    equipment = state.equipment_properties or {}
    gauges = [equipment.get(name) or {} for name in ('incident_gauge', 'transmission_gauge')]
    distances = [gauge.get('distance_from_specimen') for gauge in gauges]
    uncertainties = [(gauge.get('uncertainties') or {}).get('distance_unc') for gauge in gauges]
    segments, starts = state.segmented_pulses or {}, state.segment_raw_starts or {}
    if not (all(distances) and state.sampling_interval
            and all(segments.get(p) is not None and p in starts for p in ('incident', 'transmitted'))):
        logger.info("Front wave speed not measured: a gauge distance, a segment or the sampling interval is missing")
        return
    try:
        speed, speed_unc = calculate_measured_wave_speed(
            segments['incident'], starts['incident'], segments['transmitted'], starts['transmitted'],
            d_incident=distances[0] * 1e-3, d_transmitted=distances[1] * 1e-3,
            sampling_interval=state.sampling_interval * 1e-6,
            d_incident_unc=(uncertainties[0] or 0.0) * 1e-3, d_transmitted_unc=(uncertainties[1] or 0.0) * 1e-3,
        )
    except ValueError as exc:
        logger.warning("Front wave speed not measured: %s", exc)
        return
    qv = {'value': speed, 'unit': 'unit:M-PER-SEC', 'quantity_kind': 'qkdv:Velocity',
          'source': COMPUTED_SOURCE, 'activity': str(test_node)}
    if all(uncertainties):
        qv['uncertainty'] = speed_unc
    else:
        logger.info("Front wave speed stored without an uncertainty: a gauge has no distance uncertainty")
    node = rdf_core.create_quantity_value(
        final, qv, property_uri=f"{DYN_NS}hasMeasuredWaveSpeed",
        ontology_graph=ontology_manager.graph, ns_manager=ns_manager)
    final.add((test_node, _DYN.hasMeasuredWaveSpeed, node))


def measure_test_echo(state: Any) -> "EchoSpeed":
    """
    The transmission bar's echo speed on *state*'s raw transmitted trace.

    The pulse's first pass is the transmitted analysis window (the
    operator's, else the computed one: :func:`~dynamat.mechanical.shpb.
    pipeline.effective_windows`); the bar's length and its material's
    wave speed (the search band's centre) come from the resolved
    equipment (``state.equipment_properties['transmission_bar']``, mm and
    m/s), and so does the length's uncertainty (0 when the bar's entry
    has none).

    Returns
    -------
    EchoSpeed

    Raises
    ------
    EchoNotFound
        No echo the measurement accepts (see
        :func:`~dynamat.mechanical.shpb.core.bar_echo.measure_echo_speed`).
    ValueError
        A missing input: trace, window, sampling interval, bar length or
        wave speed.
    """
    from dynamat.mechanical.shpb.core.bar_echo import measure_echo_speed
    from dynamat.mechanical.shpb.pipeline import effective_windows

    bar = (state.equipment_properties or {}).get('transmission_bar') or {}
    trace = state.get_raw_signal('transmitted')
    window = effective_windows(state, ('transmitted',)).get('transmitted')
    missing = [name for name, value in (
        ("raw transmitted trace", trace), ("transmitted window", window),
        ("sampling interval", state.sampling_interval), ("bar length", bar.get('length')),
        ("bar wave speed", bar.get('wave_speed')),
    ) if value is None or (isinstance(value, (int, float)) and value <= 0)]
    if missing:
        raise ValueError(f"no echo speed: no {', '.join(missing)}")
    return measure_echo_speed(
        trace, window, bar_length=bar['length'] * 1e-3, bar_length_unc=(bar.get('length_unc') or 0.0) * 1e-3,
        sampling_interval=state.sampling_interval * 1e-6, reference_speed=bar['wave_speed'],
    )


def add_echo_speed(
    final: Graph, test_node: URIRef, state: Any, *, ontology_manager: OntologyManager, ns_manager: Any,
) -> URIRef | None:
    """
    State the transmission bar's ``dyn:hasEchoSpeed``, as this test measured it.

    The value (:func:`measure_test_echo`) is a statement the test's record
    makes about the bar: ``<bar> dyn:hasEchoSpeed [ ... ]`` with
    ``dc:source "Computed"`` (typed ``dyn:DeterminedValue``) and
    ``prov:wasGeneratedBy`` the test.  The bar's catalog entry is not
    touched: the consensus gathers the tests' values.  A value this
    test stated before (one the page graphs carry) is replaced.  The
    uncertainty (the bar length's and one sample of timing) is stored
    only when the bar's length has one: a timing-only figure would
    understate it (as the elastic gauge distances, 2026-10-28).  An echo
    that cannot be measured (a record too short, a missing bar length,
    a low correlation) is logged and leaves the test without one: it
    never blocks the export.  A bar whose catalog entry says its echo is
    unusable (``dyn:isEchoUnusable``) gets no value, whatever the trace.

    Returns
    -------
    rdflib.URIRef or None
        The bar the value was stated on; ``None`` when none was.
    """
    from dynamat.gui.parsers import rdf_core
    from dynamat.mechanical.shpb.core.bar_echo import EchoNotFound
    from dynamat.ontology.types import COMPUTED_SOURCE

    bar_uri = (state.equipment_form_data or {}).get(f"{DYN_NS}hasTransmissionBar")
    if not bar_uri:
        return None
    bar = URIRef(str(bar_uri))
    for node in list(final.objects(bar, _DYN.hasEchoSpeed)):
        if final.value(node, _PROV.wasGeneratedBy) == test_node:
            final.remove((bar, _DYN.hasEchoSpeed, node))
            if isinstance(node, BNode):
                rdf_core.remove_bnode_tree(final, node)
    if _echo_unusable(state, ontology_manager):
        logger.info("No echo speed stated: the catalog says %s's echo is unusable", bar)
        return None
    try:
        echo = measure_test_echo(state)
    except (EchoNotFound, ValueError) as exc:
        logger.info("Echo speed not measured: %s", exc)
        return None
    qv = {'value': echo.speed, 'unit': 'unit:M-PER-SEC', 'quantity_kind': 'qkdv:Velocity',
          'source': COMPUTED_SOURCE, 'activity': str(test_node)}
    if (state.equipment_properties or {}).get('transmission_bar', {}).get('length_unc'):
        qv['uncertainty'] = echo.uncertainty
    else:
        logger.info("Echo speed stored without an uncertainty: %s's length has none", bar)
    node = rdf_core.create_quantity_value(
        final, qv, property_uri=f"{DYN_NS}hasEchoSpeed",
        ontology_graph=ontology_manager.graph, ns_manager=ns_manager)
    final.add((bar, _DYN.hasEchoSpeed, node))
    logger.info("Echo speed %.1f +- %.1f m/s on %s (correlation %.3f)",
                echo.speed, echo.uncertainty, bar, echo.correlation)
    return bar


def _remove_values(final: Graph, subject: URIRef, prop: URIRef) -> None:
    """Remove every *prop* value of *subject*, with a blank node's own triples."""
    from dynamat.gui.parsers import rdf_core

    for node in list(final.objects(subject, prop)):
        final.remove((subject, prop, node))
        if isinstance(node, BNode):
            rdf_core.remove_bnode_tree(final, node)


def add_calibration_certificate(final: Graph, state: Any, test_id_clean: str) -> None:
    """
    Elastic tests: the ``dyn:GaugeCalibrationCertificate`` with its TC metric.

    Its ``prov:generatedAtTime`` is the time of the analysis that computed
    the TC (``dyn:hasAnalysisTimestamp``), an ``xsd:dateTime`` as PROV-O
    requires.  Until 2026-12-19 it was the test's date.
    """
    if not (state.is_elastic and state.has_metrics()):
        return
    tc = state.get_metric('TC')
    inc_gauge, trs_gauge = state.gauge_mapping.get('incident'), state.gauge_mapping.get('transmitted')
    test_uri = _DYN[test_id_clean]
    analysed = final.value(test_uri, _DYN.hasAnalysisTimestamp)
    if not (tc and not tc.skipped and inc_gauge and trs_gauge and analysed is not None):
        return
    cert = _DYN[f"CalCert_{test_id_clean}"]
    final.add((cert, RDF.type, _DYN.GaugeCalibrationCertificate))
    final.add((cert, _DYN.hasIncidentGauge, URIRef(inc_gauge)))
    final.add((cert, _DYN.hasTransmissionGauge, URIRef(trs_gauge)))
    final.add((cert, _PROV.wasGeneratedBy, test_uri))
    final.add((cert, _PROV.generatedAtTime, RDFLiteral(str(analysed), datatype=XSD.dateTime)))
    measurement = BNode()
    final.add((cert, _DQV.hasQualityMeasurement, measurement))
    final.add((measurement, _DQV.isMeasurementOf, _DYN.Metric_TC))
    final.add((measurement, _DQV.value, RDFLiteral(tc.value, datatype=XSD.double)))
    final.add((test_uri, _DYN.hasCalibrationCertificate, cert))
    # rdf:type hints for sh:class, stripped before writing
    final.add((URIRef(inc_gauge), RDF.type, _DYN.StrainGauge))
    final.add((URIRef(trs_gauge), RDF.type, _DYN.StrainGauge))
    final.add((_DYN.Metric_TC, RDF.type, _DQV.Metric))
    logger.info("Added GaugeCalibrationCertificate CalCert_%s with TC=%.4f", test_id_clean, tc.value)


def apply_test_stamps(
    final: Graph, test_node: URIRef, user: str, *, is_new: bool, target_ttl: Path,
    now: datetime | None = None, keep_operator: bool = False,
) -> None:
    """
    Operator and provenance stamps on the test (or its shift search), through the shared stamp writer.

    :func:`dynamat.ontology.provenance.apply_provenance_stamps` decides
    the stamps: a new test gets creation stamps, an edit keeps the stored
    ``dyn:hasCreatedBy`` / ``dyn:hasCreatedDate`` of *target_ttl* (fresh
    ones when it cannot be read or has none) and gets modification stamps.
    Any stamp already on the node (from a page graph) is replaced.

    ``dyn:hasUser`` is *user*, or with *keep_operator* the one(s) the
    stored record names on an edit: saving a test again does not change
    who fired the shot.
    """
    from dynamat.ontology.provenance import apply_provenance_stamps, read_creation_stamps

    existing, operators = None, []
    if not is_new:
        existing = {}
        try:
            stored = Graph()
            stored.parse(str(target_ttl), format="turtle")
            existing = read_creation_stamps(stored, test_node)
            if keep_operator:
                operators = list(stored.objects(test_node, _DYN.hasUser))
        except Exception as exc:  # unreadable stored TTL: credit this export as the creation
            logger.warning("Could not load existing provenance from %s: %s; fresh creation stamps",
                           target_ttl, exc)
    _write_stamps(final, test_node, operators or [URIRef(user)],
                  apply_provenance_stamps({}, user, existing=existing, now=now))


def _write_stamps(final: Graph, node: URIRef, users: Iterable[URIRef], stamps: dict[str, Any]) -> None:
    """Set ``dyn:hasUser`` and the provenance *stamps* on *node*, replacing any it has."""
    from dynamat.ontology.provenance import HAS_APP_VERSION, STAMP_PREDICATES

    final.remove((node, _DYN.hasUser, None))
    for predicate in STAMP_PREDICATES:
        final.remove((node, URIRef(predicate), None))
    for who in users:
        final.add((node, _DYN.hasUser, who))
    for predicate, value in stamps.items():
        if predicate == HAS_APP_VERSION:
            obj = RDFLiteral(str(value), datatype=XSD.string)
        elif predicate.endswith("By"):
            obj = URIRef(str(value))
        else:
            # A stored creation date may be a plain xsd:date (both are allowed).
            text = str(value)
            obj = RDFLiteral(text, datatype=XSD.dateTime if "T" in text else XSD.date)
        final.add((node, URIRef(predicate), obj))


def add_analysis_run(
    final: Graph, test_node: URIRef, user: str, *, raw_file: URIRef,
    processed: Iterable[URIRef], now: datetime | None = None,
) -> URIRef:
    """
    Record the analysis that made this record as an activity of its own.

    The run is named after the test and the time of its analysis
    (``<test>_Analysis_<YYYYMMDDTHHMMSS>``, from ``dyn:hasAnalysisTimestamp``;
    *now* for a record without one) and becomes the test's current analysis
    (``dyn:hasAnalysis``).

    Parameters
    ----------
    final : rdflib.Graph
        The record's graph; mutated.
    test_node : URIRef
        The test.
    user : str
        Full ``dyn:User`` URI of the analyst.
    raw_file : URIRef
        Node of the raw CSV it read.
    processed : iterable of URIRef
        Nodes of the files it made.
    now : datetime or None, optional
        Stamp time; defaults to now.

    Returns
    -------
    URIRef
        The run.
    """
    from dynamat.ontology.provenance import add_code_stamps, apply_provenance_stamps, running_code

    stated = final.value(test_node, _DYN.hasAnalysisTimestamp)
    analysed = datetime.fromisoformat(str(stated)) if stated is not None else now or datetime.now()
    run = URIRef(f"{test_node}_Analysis_{analysed:%Y%m%dT%H%M%S}")
    final.add((run, RDF.type, _DYN.SHPBAnalysisActivity))
    final.add((run, _PROV.used, raw_file))
    final.add((run, _PROV.wasInformedBy, test_node))
    final.add((run, _PROV.endedAtTime, RDFLiteral(analysed.isoformat(), datatype=XSD.dateTime)))
    _write_stamps(final, run, [URIRef(user)], apply_provenance_stamps({}, user, now=now))
    add_code_stamps(final, run, running_code())
    for node in processed:
        final.add((node, _PROV.wasGeneratedBy, run))
    final.set((test_node, _DYN.hasAnalysis, run))
    return run


def validation_scope(graph: Graph) -> set[str]:
    """Subjects the record owns (:func:`~dynamat.ontology.input_contract.record_subjects`) with any non-``rdf:type`` triple.

    A subject whose only predicate is ``rdf:type`` is a type hint added
    for ``sh:class`` (gauges on a calibration certificate,
    ``dyn:Metric_TC``) and stripped before writing; in scope, a catalog
    ``dyn:StrainGauge`` would trip the creation-stamp rule (finding H8).
    The transmission bar the record states its ``dyn:hasEchoSpeed`` on is
    not the record's either (it does not type it): its value node is.
    """
    from dynamat.ontology.input_contract import record_subjects

    owned = record_subjects(graph)
    return {str(s) for s in set(graph.subjects())
            if str(s) in owned and set(graph.predicates(s)) - {RDF.type}}


def drop_reference_types(final: Graph, ontology_graph: Graph) -> None:
    """
    Remove the ``rdf:type`` hints of a catalog entry the record states something about.

    The page graphs type every individual an object property names with
    the property's range (``form_graph``), for the gate's ``sh:class``;
    a subject left with only those is stripped before writing.  The
    transmission bar is no longer such a subject: the record states its
    ``dyn:hasEchoSpeed``.  Its hint would make it the record's own node
    (in the gate's scope, where the creation-stamp rule fails on it) and
    be written into the test file.  An IRI the ontology graph types is
    a catalog entry (the ontology graph holds no test or specimen
    record), so its hints go; the gate types it from the catalog
    (:func:`~dynamat.ontology.input_contract.augment_with_external_types`)
    and leaves it out of scope
    (:func:`~dynamat.ontology.input_contract.record_subjects`).
    Hint-only subjects keep their hints for the gate, as before.
    """
    for subject in {s for s in final.subjects(RDF.type, None) if isinstance(s, URIRef)}:
        if set(final.predicates(subject)) - {RDF.type} and (subject, RDF.type, None) in ontology_graph:
            final.remove((subject, RDF.type, None))


def _gate_type_source(final: Graph, state: Any, ontology_manager: OntologyManager, save_dir: Path) -> Any:
    """Where the gate's ``sh:class`` type stubs come from: the ontology graph plus the specimen record.

    The record references catalog individuals (bars, gauges, shaper,
    materials, the user), which the ontology graph types, and one
    data-tree node: its ``dyn:performedOn`` specimen.  That node's
    ``rdf:type`` triples are read from its own record
    (``<save_dir>/<specimen ID>_specimen.ttl``, the file
    :func:`link_test_to_specimen` updates) into a small side graph, and
    the two are read together (:class:`rdflib.graph.ReadOnlyGraphAggregate`,
    the type source of :func:`dynamat.ontology.tree_validation.validate_data_tree`),
    so the ontology graph is never written: a save used to parse the
    whole specimen tree into it, +63k triples per save.  A missing or
    unreadable record leaves the specimen untyped and the gate reports
    the ``sh:class`` violation on ``dyn:performedOn``, as an absent
    specimen always did.  An elastic test names no specimen: the
    ontology graph alone.
    """
    from rdflib.graph import ReadOnlyGraphAggregate

    graph = ontology_manager.graph
    untyped = [o for o in set(final.objects(None, _DYN.performedOn))
               if isinstance(o, URIRef) and (o, RDF.type, None) not in graph]
    if not untyped or state.is_elastic or not state.specimen_id:
        return graph
    types = Graph()
    specimen_ttl = save_dir / f"{state.specimen_id}_specimen.ttl"
    if specimen_ttl.exists():
        record = Graph()
        try:
            record.parse(specimen_ttl, format="turtle")
        except (OSError, SyntaxError) as exc:  # SyntaxError: rdflib's BadSyntax
            logger.warning("Specimen record %s cannot be read for the gate: %s", specimen_ttl, exc)
        for node in untyped:
            for triple in record.triples((node, RDF.type, None)):
                types.add(triple)
    return ReadOnlyGraphAggregate([graph, types])


def promote_staging(staging_dir: Path, save_dir: Path) -> list[Path]:
    """Move every staged file to the same relative path under *save_dir*; remove the staging tree."""
    moved = []
    for src in sorted(staging_dir.rglob("*")):
        if src.is_dir():
            continue
        dst = save_dir / src.relative_to(staging_dir)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        move_when_free(src, dst)
        moved.append(dst)
    shutil.rmtree(staging_dir, ignore_errors=True)
    return moved


def link_test_to_specimen(
    specimen_dir: Path, specimen_id: str, specimen_uri: str | None, test_id_clean: str,
    *, writer: InstanceWriter,
) -> bool:
    """
    Add ``dyn:hasSHPBCompressionTest`` to the specimen TTL; ``False`` when it could not.

    The link is written into the specimen file's text
    (:func:`rdf_core.add_triple`); one already there is a success.  Until
    2026-10-16 this was ``InstanceWriter.update_instance``, which replaced
    the property's value and re-serialized the whole file.  A specimen has
    one test file, whose URI is deterministic (``DYNML_<id>_SHPBTest``;
    all 201 links in the data tree checked that day), so adding is the
    same as replacing.  Bumps the ontology's disk-reload count, which
    ``update_instance`` did: the record write has no other bump.
    """
    from dynamat.gui.parsers import rdf_core

    specimen_ttl = specimen_dir / f"{specimen_id}_specimen.ttl"
    if not specimen_ttl.exists():
        logger.warning("Specimen TTL not found: %s", specimen_ttl)
        return False
    try:
        rdf_core.add_triple(
            specimen_ttl, specimen_uri or f"dyn:{specimen_id.replace('-', '_')}",
            "dyn:hasSHPBCompressionTest", f"dyn:{test_id_clean}", writer.ns_manager,
        )
        writer.ontology.bump_disk_reload_count()
        return True
    except Exception as exc:  # the test is written; a failed back-link is reported
        logger.error("Failed to link test to specimen: %s", exc)
        return False


def trigger_consensus(state: Any, ontology_manager: OntologyManager, user: str) -> list[str]:
    """
    The post-write consensus trigger (non-blocking), run in the name of *user* (a full ``dyn:User`` URI).

    Every test: the transmission bar's echo speed (``hasEchoSpeed`` on the
    bar) and its material's wave speed (``hasWaveSpeed``), and the pulse
    shaper's rise time when the test names a shaper; each runs when the
    count of contributing tests reaches ``MIN_CONSENSUS_TESTS`` and is a
    multiple of ``CONSENSUS_TRIGGER_INTERVAL``.  The rise time is kept
    per bar system: counted and updated for the test's incident bar
    only.  (Until 2026-12-10 the wave speed ran for elastic tests only,
    from the incident bar's material.)

    Returns
    -------
    list of str
        What ran (``"hasEchoSpeed"``, ``"hasWaveSpeed"``, ``"hasRiseTime"``).
    """
    from dynamat.config import config

    ran: list[str] = []
    try:
        from dynamat.ontology.consensus import ConsensusRunner

        runner = ConsensusRunner(ontology_manager)
        form = state.equipment_form_data or {}
        trs_bar = form.get(f"{DYN_NS}hasTransmissionBar")
        bar_material = (state.equipment_properties or {}).get('transmission_bar', {}).get('material_uri')
        shaper = form.get(f"{DYN_NS}hasPulseShaper")
        incident_bar = form.get(f"{DYN_NS}hasIncidentBar")
        for subject, prop, bar_system in ((trs_bar, "hasEchoSpeed", None),
                                          (bar_material, "hasWaveSpeed", None),
                                          (shaper, "hasRiseTime", incident_bar)):
            if not subject:
                continue
            n = runner.count_tests(subject, prop, bar_system)
            if n >= config.MIN_CONSENSUS_TESTS and n % config.CONSENSUS_TRIGGER_INTERVAL == 0:
                runner.run(subject, property_name=prop, bar_system=bar_system, user=user)
                ran.append(prop)
                logger.info("%s consensus updated (N=%d)", prop, n)
    except Exception as exc:  # consensus never blocks a saved test
        logger.warning("Consensus update skipped: %s", exc)
    return ran


# ============================================================================
# The bundle
# ============================================================================

@dataclass(frozen=True)
class RecordWriteResult:
    """
    Outcome of :func:`write_test_bundle`.

    Attributes
    ----------
    test_id : str
    stage : {"analysis", "setup"}
    dry_run : bool
    written : bool
        ``True`` when the bundle was promoted into *save_dir*.
    ttl_path : pathlib.Path or None
        The test TTL written (or that would be).
    save_dir : pathlib.Path or None
    is_new : bool
        Creation (``True``) or edit stamps.
    report : ValidationReport or None
        The gate's report; ``None`` when an error stopped the write
        before the gate.
    graph : rdflib.Graph or None
        The graph validated (type hints included).
    files : tuple of pathlib.Path
        Files promoted (empty on a dry run or a refusal).
    linked_specimen : bool
        The specimen TTL got its ``dyn:hasSHPBCompressionTest`` link.
    consensus : tuple of str
        Consensus runs triggered.
    errors : tuple of str
    """

    test_id: str
    stage: Stage
    dry_run: bool
    written: bool = False
    ttl_path: Path | None = None
    save_dir: Path | None = None
    is_new: bool = True
    report: ValidationReport | None = None
    graph: Graph | None = None
    files: tuple[Path, ...] = ()
    linked_specimen: bool = False
    consensus: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """No error and the gate passed."""
        return not self.errors and self.report is not None and bool(self.report.conforms)


def record_save_dir(state: Any, *, create: bool = False) -> Path:
    """
    Where the test bundle goes: the specimen folder (either root), or the
    elastic test's folder.

    Raises
    ------
    ValueError
        A specimen test without ``specimen_id``.
    FileNotFoundError
        The specimen folder does not exist.
    """
    from dynamat.config import config

    if state.is_elastic:
        folder = config.ELASTIC_DIR / state.test_id.replace('-', '_')
        if create:
            folder.mkdir(parents=True, exist_ok=True)
        return folder
    if not state.specimen_id:
        raise ValueError("No specimen ID available")
    folder = config.resolve_specimen_dir(state.specimen_id)
    if not folder.exists():
        raise FileNotFoundError(f"Specimen directory not found: {folder}")
    return folder


def write_test_bundle(
    state: Any,
    *,
    ontology_manager: OntologyManager,
    user: str,
    stage: Stage = "analysis",
    is_new: bool = True,
    dry_run: bool = False,
    export_data: dict[str, Any] | None = None,
    page_graphs: dict[str, Graph] | None = None,
    writer: InstanceWriter | None = None,
    run_consensus: bool = True,
    now: datetime | None = None,
) -> RecordWriteResult:
    """
    Stage, gate and write one SHPB test bundle.

    Parameters
    ----------
    state : object
        The analysis state (the wizard's ``SHPBAnalysisState`` or a
        :class:`~dynamat.mechanical.shpb.pipeline.AnalysisState`):
        ``test_id``, ``specimen_id`` / ``specimen_uri`` (specimen tests),
        ``raw_df`` + ``column_mapping`` (analysis), the form data, the
        calculation results and the metrics result.
    ontology_manager : OntologyManager
        Ontology (writer, gate, units).
    user : str
        Full ``dyn:User`` URI of the person saving: the stamps, the
        analyst of the analysis run, and the test's operator
        (``dyn:hasUser``) when it is new or its record names none.
    stage : {"analysis", "setup"}, optional
        ``"setup"``: conditions-only record, gated with the setup stage
        shape, no files.
    is_new : bool, optional
        ``False``: an edit of the TTL at the target path (stored
        creation stamps and operator kept).
    dry_run : bool, optional
        Stage into a temporary folder outside the data tree, gate, and
        write nothing.
    export_data : dict or None, optional
        Consensus exclusions / reason; defaults to ``state.export_form_data``.
    page_graphs : dict or None, optional
        The wizard's recorded page graphs; ``None`` builds them.
    writer : InstanceWriter or None, optional
        Built from *ontology_manager* when ``None``.
    run_consensus : bool, optional
        Run the consensus trigger after an applied analysis write.
    now : datetime or None, optional
        Stamp time; defaults to now.

    Returns
    -------
    RecordWriteResult
        Never raises for a gate refusal (``report.conforms`` False); an
        unexpected failure is in ``errors`` with nothing promoted.
    """
    from dynamat.gui.parsers import InstanceWriter, rdf_core
    from dynamat.ontology.input_contract import augment_with_external_types, get_cached_contract
    from dynamat.ontology.kept_analyses import add_kept_versions
    from dynamat.ontology.provenance import MissingUserError
    from dynamat.ontology.record_stages import SHPB_SETUP_SHAPE

    test_id = state.test_id or ""
    if not test_id:
        return RecordWriteResult(test_id="", stage=stage, dry_run=dry_run, errors=("No test ID available",))
    if not user:
        return RecordWriteResult(test_id=test_id, stage=stage, dry_run=dry_run,
                               errors=(str(MissingUserError("No active user: a test records its operator")),))
    writer = writer or InstanceWriter(ontology_manager)
    ns = writer.ns_manager
    clean = test_id.replace('-', '_')
    staging_dir: Path | None = None
    promoted = False
    try:
        save_dir = record_save_dir(state, create=not dry_run)
        target_ttl = save_dir / f"{clean}.ttl"
        final = assemble_test_graph(state, ontology_manager=ontology_manager, writer=writer, user=user,
                                    export_data=export_data, stage=stage, page_graphs=page_graphs)
        staging_dir = (Path(tempfile.mkdtemp(prefix="shpb_dry_")) if dry_run else save_dir / ".staging")
        if staging_dir.exists() and not dry_run:
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)
        test_node = _DYN[clean]
        timestamp = (now or datetime.now()).isoformat()

        if stage == "analysis":
            processed = _stage_files(state, final, staging_dir, clean, ns, timestamp)
            set_pulse_speed(final, test_node, state, ontology_manager=ontology_manager, ns_manager=ns)
            add_measured_pulse_properties(final, test_node, state, ontology_manager=ontology_manager,
                                          ns_manager=ns)
            add_calibration_certificate(final, state, clean)
            add_analysis_run(final, test_node, user, raw_file=_DYN[f"{clean}_raw_csv"],
                             processed=processed, now=now)
        apply_test_stamps(final, test_node, user, is_new=is_new, target_ttl=target_ttl, now=now,
                          keep_operator=True)
        # The shift search is an activity too: its operator and stamps (an
        # edit keeps the stored search's creation stamps, if it had one).
        for activity in list(final.subjects(RDF.type, _DYN.ShiftSearchActivity)):
            apply_test_stamps(final, activity, user, is_new=is_new, target_ttl=target_ttl, now=now)
        _log_duplicates(final)
        drop_reference_types(final, ontology_manager.graph)

        contract = get_cached_contract(ontology_manager)
        report = contract.validate_graph(
            augment_with_external_types(final, _gate_type_source(final, state, ontology_manager, save_dir)),
            merge_ontology=False, scope_subjects=validation_scope(final),
            stage_shapes=[str(SHPB_SETUP_SHAPE)] if stage == "setup" else (),
        )
        result_kw = dict(test_id=test_id, stage=stage, dry_run=dry_run, ttl_path=target_ttl,
                         save_dir=save_dir, is_new=is_new, report=report, graph=final)
        if not report.conforms or dry_run:
            return RecordWriteResult(**result_kw)

        for s, o in list(final.subject_objects(RDF.type)):
            if not set(final.predicates(s)) - {RDF.type}:
                final.remove((s, RDF.type, o))
        if stage == "analysis":
            # After the gate: each kept version passed it when it was saved,
            # and a rule added since must not stop a new analysis.
            add_kept_versions(final, test_node, save_dir)
        rdf_core.save_graph(final, staging_dir / f"{clean}.ttl", exact=_pulse_speed_values(final, test_node))
        files = promote_staging(staging_dir, save_dir)
        promoted = True
        state.exported_file_path = str(target_ttl)

        linked = False
        if not state.is_elastic:
            linked = link_test_to_specimen(save_dir, state.specimen_id, state.specimen_uri, clean, writer=writer)
        consensus = (trigger_consensus(state, ontology_manager, user)
                     if run_consensus and stage == "analysis" else [])
        logger.info("Test %s written to %s", test_id, target_ttl)
        return RecordWriteResult(**result_kw, written=True, files=tuple(files), linked_specimen=linked,
                               consensus=tuple(consensus))
    except Exception as exc:  # report, never leave a half-written bundle
        logger.error("Writing test %s failed: %s", test_id, exc, exc_info=True)
        return RecordWriteResult(test_id=test_id, stage=stage, dry_run=dry_run, is_new=is_new,
                               errors=(f"{type(exc).__name__}: {exc}",))
    finally:
        if staging_dir is not None and not promoted and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _stage_files(
    state: Any, final: Graph, staging_dir: Path, clean: str, ns: Any, timestamp: str,
) -> list[URIRef]:
    """
    Raw CSV, processed CSV and parquet into *staging_dir*, with their file metadata on *final*.

    A processed file's node is named after its bytes, known only now: the
    page graphs' ``<test>_processed_csv`` is renamed wherever it occurs.

    Returns
    -------
    list of URIRef
        The processed files' nodes; empty without calculation results.
    """
    import pandas as pd

    from dynamat.gui.parsers import rdf_core
    from dynamat.ontology.payload_checksum import digest_bytes, processed_file_name
    from .csv_data_handler import CSVDataHandler

    def lit(value):
        return rdf_core.convert_to_rdf_value(value, ns)

    if state.raw_df is None:
        raise ValueError("Raw data not available")
    raw_dir = staging_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rename = {source: target for target, source in state.column_mapping.items() if source}
    handler = CSVDataHandler(state.raw_df.rename(columns=rename))
    handler.validate_structure()
    csv_path = raw_dir / f"{clean}_raw.csv"
    handler.save_to_csv(csv_path)
    _describe_file(final, rdf_core.create_instance_uri(f"{clean}_raw_csv", ns), csv_path,
                   staging_dir, timestamp, lit)

    if not state.calculation_results:
        return []
    processed_dir = staging_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    # Scalar uncertainty channels live on the DataSeries as
    # qudt:relativeStandardUncertainty, not as per-point columns.
    series = {k: v for k, v in state.calculation_results.items() if hasattr(v, '__len__')}
    frame = pd.DataFrame(series)
    processed_path = processed_dir / f"{clean}_processed.csv"
    csv = processed_files.csv_bytes(frame)
    processed_path.write_bytes(csv)
    processed_node = _DYN[processed_file_name(clean, "csv", digest_bytes(csv))]
    _rename_node(final, _DYN[f"{clean}_processed_csv"], processed_node)
    final.remove((processed_node, _DYN.hasColumnCount, None))
    _describe_file(final, processed_node, processed_path, staging_dir, timestamp, lit)

    parquet = processed_files.parquet_bytes(frame)
    if parquet is None:
        return [processed_node]
    parquet_path = processed_dir / f"{clean}_processed.parquet"
    parquet_path.write_bytes(parquet)
    parquet_node = _DYN[processed_file_name(clean, "parquet", digest_bytes(parquet))]
    final.add((parquet_node, RDF.type, _DYN.AnalysisFile))
    _describe_file(final, parquet_node, parquet_path, staging_dir, timestamp, lit)
    final.set((parquet_node, _DYN.hasFileFormat, lit("parquet")))
    final.set((parquet_node, _DYN.hasDataPointCount, lit(len(frame))))
    final.set((parquet_node, _DYN.hasColumnCount, lit(len(frame.columns))))
    final.set((parquet_node, _DYN.hasCompression, lit(processed_files.PARQUET_COMPRESSION)))
    final.set((parquet_node, _DYN.hasRowGroupSize, lit(processed_files.PARQUET_ROW_GROUP)))
    test_node = rdf_core.create_instance_uri(clean, ns)
    final.add((test_node, _DYN.hasAnalysisFile, parquet_node))
    # Every series in the CSV is in the parquet twin too.
    for series_node in list(final.subjects(_DYN.hasDataFile, processed_node)):
        final.add((series_node, _DYN.hasDataFile, parquet_node))
    return [processed_node, parquet_node]


def _rename_node(graph: Graph, old: URIRef, new: URIRef) -> None:
    """Replace *old* by *new* in every triple of *graph*, as subject and as object."""
    for s, p, o in [*graph.triples((old, None, None)), *graph.triples((None, None, old))]:
        graph.remove((s, p, o))
        graph.add((new if s == old else s, p, new if o == old else o))


def _describe_file(
    final: Graph, node: URIRef, path: Path, staging_dir: Path, timestamp: str, lit: Callable[[Any], Any],
) -> None:
    """Set where a staged file is, its size, date and checksum on its ``dyn:AnalysisFile`` *node*."""
    from dynamat.ontology.payload_checksum import digest_file, write_checksum

    final.set((node, _DYN.hasFilePath, lit(path.relative_to(staging_dir).as_posix())))
    final.set((node, _DYN.hasFileName, lit(path.name)))
    final.set((node, _DYN.hasFileSize, lit(path.stat().st_size)))
    final.set((node, _DYN.hasCreatedDate, lit(timestamp)))
    write_checksum(final, node, digest_file(path))


def _log_duplicates(final: Graph) -> None:
    """Log every (subject, predicate) with more than one object: the sh:maxCount 1 suspects."""
    by_sp: dict[tuple, set] = defaultdict(set)
    for s, p, o in final:
        by_sp[(s, p)].add(o)
    dups = [(s, p, vs) for (s, p), vs in by_sp.items() if len(vs) > 1]
    if not dups:
        return
    logger.info("[export-dup-scan] %d (subject, predicate) pairs carry > 1 distinct object", len(dups))
    for s, p, vs in dups:
        logger.info("[export-dup-scan]   %s -> %s   (%d values)",
                    str(s).rsplit('#', 1)[-1].rsplit('/', 1)[-1],
                    str(p).rsplit('#', 1)[-1].rsplit('/', 1)[-1], len(vs))
