"""
Build the windowed + processed DataSeries graph for an SHPB test.

Role
----
Assembles the RDF graph fragment that represents the calculator's
output series — one ``dyn:AnalysisFile`` for the processed CSV, the
four windowed ``dyn:DataSeries`` (time / incident / transmitted /
reflected), and one processed ``dyn:DataSeries`` per calculator
output column. Series metadata (series-type URI, unit, quantity
kind, derivation map, uncertainty key map) comes from
``mechanical.shpb.io.series_config``; gauge / raw / file-context
linkage comes from the wizard state passed in by the caller.

Pure I/O — no Qt, no state mutation. The caller (typically the
results page) consumes the returned ``(graph, processed_file_uri,
windowed_uris, processed_uris)`` tuple and assigns the URIs into
its state. Errors surface as ``ValueError`` for the caller to
log + dialog.

Ontology Terms
--------------
- ``dyn:AnalysisFile`` — processed-CSV file instance
- ``dyn:DataSeries`` (subclass ``dyn:ProcessedData``) — windowed
  + processed series instances
- ``dyn:hasSeriesType`` / ``dyn:hasSeriesUnit`` /
  ``dyn:hasQuantityKind`` / ``dyn:hasAnalysisMethod`` — per-series
  metadata
- ``dyn:derivedFrom`` — provenance link from each processed series
  back to its raw windowed-pulse sources (transitive walk of the
  :data:`SHPB_PROVENANCE_RULES` graph)
- ``dyn:measuredBy`` — windowed series → strain gauge link
- ``qudt:relativeStandardUncertainty`` — propagated relative
  uncertainty from the calculator, looked up via the rule's
  ``unc_channel`` field

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.series_config` — supplies
  ``get_series_metadata`` / ``get_windowed_series_metadata``
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — supplies
  :data:`SHPB_PROVENANCE_RULES` and :func:`walk_to_pulses` for
  derivation + uncertainty-channel resolution
- :mod:`dynamat.gui.parsers.rdf_core` — supplies
  ``setup_namespaces`` for the new graph
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.results_page` —
  primary consumer
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF, XSD

from ....gui.parsers import rdf_core
from ..core import SHPB_PROVENANCE_RULES, walk_to_pulses
from .series_config import (
    get_series_metadata,
    get_windowed_series_metadata,
)

logger = logging.getLogger(__name__)

_DYN_NS = "https://dynamat.utep.edu/ontology#"
_QUDT_SCHEMA_NS = "http://qudt.org/schema/qudt/"


def _add_data_series(
    g: Graph, writer, form_data: Dict[str, Any], meta: Dict[str, Any], instance_id: str
) -> URIRef:
    """Create a DataSeries instance and declare its SeriesType.

    Wraps ``writer.create_single_instance`` and adds the second
    ``rdf:type dyn:DataSeries`` plus the SeriesType declaration
    needed for SHACL validation.
    """
    DYN = Namespace(_DYN_NS)
    ref = writer.create_single_instance(
        g, form_data, f"{_DYN_NS}ProcessedData", instance_id
    )
    g.add((ref, RDF.type, DYN.DataSeries))
    g.add((URIRef(meta["series_type"]), RDF.type, DYN.SeriesType))
    return ref


def build_series_graph(
    *,
    results: Dict[str, Any],
    test_id: str,
    is_elastic: bool,
    gauge_mapping: Dict[str, Optional[str]],
    raw_series_uris: Dict[str, str],
    instance_writer,
) -> Tuple[Graph, str, Dict[str, str], Dict[str, str]]:
    """
    Build the series graph for an SHPB test's calculator outputs.

    Parameters
    ----------
    results : dict
        Calculator output dict (keyed by column name → numpy array
        for series, scalars for relative-uncertainty fields).
        Insertion order is preserved into ``hasColumnIndex``.
    test_id : str
        Test instance ID prefix used for child instance IDs (e.g.
        ``DYNML_A356_0001_SHPBTest`` → series IDs like
        ``DYNML_A356_0001_SHPBTest_stress_1w``).
    is_elastic : bool
        ``True`` for bar-on-bar calibration tests; the
        ``reflected_windowed`` series is omitted.
    gauge_mapping : dict
        ``{'incident', 'transmitted'}`` → strain-gauge URI. Used to
        attach ``dyn:measuredBy`` on windowed series whose metadata
        sets ``requires_gauge``.
    raw_series_uris : dict
        Raw-source-name (e.g. ``'incident'``, ``'time'``) → raw
        ``dyn:DataSeries`` URI on the existing test graph. Used for
        windowed-series ``dyn:derivedFrom`` linkage.
    instance_writer : InstanceWriter
        Writer providing ``ns_manager`` and
        ``create_single_instance`` (the SHPB wizard's per-page
        ``self._instance_writer``).

    Returns
    -------
    tuple of (Graph, str, dict, dict)
        ``(graph, processed_file_uri, windowed_uris,
        processed_uris)`` — the assembled graph, the URI of the new
        ``AnalysisFile`` instance, and the windowed / processed
        DataSeries URI maps the caller assigns into its state.

    Raises
    ------
    ValueError
        If ``results`` is empty.
    """
    if not results:
        raise ValueError("Calculation results not available")

    ontology_manager = instance_writer.ontology
    DYN = Namespace(_DYN_NS)
    QUDT = Namespace(_QUDT_SCHEMA_NS)
    g = Graph()
    rdf_core.setup_namespaces(g, instance_writer.ns_manager)

    csv_col_lookup = {
        k: idx
        for idx, (k, v) in enumerate(results.items())
        if hasattr(v, "__len__")
    }
    first_key = next(iter(results))
    n_points = len(results[first_key])

    # ---- Processed AnalysisFile ----
    processed_file_form = {
        f"{_DYN_NS}hasFilePath": "processed_results.csv",
        f"{_DYN_NS}hasFileFormat": "csv",
        f"{_DYN_NS}hasDataPointCount": n_points,
        f"{_DYN_NS}hasColumnCount": len(results),
    }
    processed_file_ref = instance_writer.create_single_instance(
        g, processed_file_form, f"{_DYN_NS}AnalysisFile", f"{test_id}_processed_csv"
    )
    processed_file_uri = str(processed_file_ref)

    # ---- Windowed DataSeries ----
    windowed_meta = get_windowed_series_metadata(ontology_manager)
    if is_elastic:
        windowed_meta = {
            k: v for k, v in windowed_meta.items() if k != "reflected_windowed"
        }

    inc_gauge = gauge_mapping.get("incident")
    tra_gauge = gauge_mapping.get("transmitted")
    gauge_for_windowed = {
        "incident_windowed": inc_gauge,
        "transmitted_windowed": tra_gauge,
        "reflected_windowed": inc_gauge,  # reflected is on the incident bar
    }

    windowed_uris: Dict[str, str] = {}
    for series_name, meta in windowed_meta.items():
        raw_source = meta.get("raw_source")
        raw_uri = raw_series_uris.get(raw_source) if raw_source else None

        form_data: Dict[str, Any] = {
            f"{_DYN_NS}hasSeriesType": meta["series_type"],
            f"{_DYN_NS}hasColumnName": series_name,
            f"{_DYN_NS}hasLegendName": meta["legend_name"],
            f"{_DYN_NS}hasDataFile": str(processed_file_ref),
            f"{_DYN_NS}hasDataPointCount": n_points,
            f"{_DYN_NS}hasProcessingMethod": "Pulse windowing and segmentation",
            f"{_DYN_NS}hasFilterApplied": False,
        }
        if meta.get("unit"):
            form_data[f"{_DYN_NS}hasSeriesUnit"] = meta["unit"]
        if meta.get("quantity_kind"):
            form_data[f"{_DYN_NS}hasQuantityKind"] = meta["quantity_kind"]
        if raw_uri:
            form_data[f"{_DYN_NS}derivedFrom"] = raw_uri

        gauge_uri = gauge_for_windowed.get(series_name)
        if gauge_uri and meta.get("requires_gauge"):
            form_data[f"{_DYN_NS}measuredBy"] = gauge_uri

        form_data[f"{_DYN_NS}hasColumnIndex"] = csv_col_lookup.get(series_name, 0)

        ref = _add_data_series(
            g, instance_writer, form_data, meta, f"{test_id}_{series_name}"
        )
        windowed_uris[series_name] = str(ref)

    # ---- Processed DataSeries ----
    processed_uris: Dict[str, str] = {}
    series_meta = get_series_metadata(ontology_manager)

    for col_name, data_array in results.items():
        if col_name.endswith("_windowed"):
            continue

        meta = series_meta.get(col_name)
        if not meta:
            continue

        # Analysis-method annotation derives from the column suffix;
        # SHPB_PROVENANCE_RULES alone owns derivation + uncertainty.
        if col_name.endswith("_1w"):
            method = "1-wave"
        elif col_name.endswith("_3w"):
            method = "3-wave"
        else:
            method = meta.get("analysis_method")

        # dyn:derivedFrom: transitive walk to raw windowed pulses.
        rule = SHPB_PROVENANCE_RULES.get(col_name)
        derived_uris = []
        if rule is not None:
            for source in walk_to_pulses(col_name):
                w_key = f"{source}_windowed"
                if w_key in windowed_uris:
                    derived_uris.append(windowed_uris[w_key])

        form_data: Dict[str, Any] = {
            f"{_DYN_NS}hasSeriesType": meta["series_type"],
            f"{_DYN_NS}hasLegendName": meta["legend_name"],
            f"{_DYN_NS}hasColumnName": col_name,
            f"{_DYN_NS}hasDataFile": str(processed_file_ref),
            f"{_DYN_NS}hasDataPointCount": len(data_array),
            f"{_DYN_NS}hasProcessingMethod": "SHPB stress-strain calculation",
            f"{_DYN_NS}hasFilterApplied": False,
        }
        if meta.get("unit"):
            form_data[f"{_DYN_NS}hasSeriesUnit"] = meta["unit"]
        if meta.get("quantity_kind"):
            form_data[f"{_DYN_NS}hasQuantityKind"] = meta["quantity_kind"]
        if method:
            form_data[f"{_DYN_NS}hasAnalysisMethod"] = method

        if len(derived_uris) == 1:
            form_data[f"{_DYN_NS}derivedFrom"] = derived_uris[0]
        elif len(derived_uris) > 1:
            form_data[f"{_DYN_NS}derivedFrom"] = derived_uris

        form_data[f"{_DYN_NS}hasColumnIndex"] = csv_col_lookup.get(col_name, 0)

        ref = _add_data_series(
            g, instance_writer, form_data, meta, f"{test_id}_{col_name}"
        )

        # Relative uncertainty from the calculator becomes a literal
        # on the new series — no QV BNode for relative scalars.
        if rule is not None and rule.unc_channel:
            unc_result_key = f"relative_uncertainty_{rule.unc_channel}"
            rel_unc = results.get(unc_result_key, 0.0)
            if isinstance(rel_unc, (int, float)) and rel_unc > 0:
                g.add(
                    (
                        ref,
                        QUDT.relativeStandardUncertainty,
                        Literal(float(rel_unc), datatype=XSD.double),
                    )
                )

        processed_uris[col_name] = str(ref)

    logger.info(
        "Built series graph: %d windowed, %d processed",
        len(windowed_uris),
        len(processed_uris),
    )
    return g, processed_file_uri, windowed_uris, processed_uris
