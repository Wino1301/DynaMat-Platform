"""
Build the windowed + processed DataSeries graph for an SHPB test.

Role
----
Assembles the RDF graph fragment that represents the calculator's
output series — one ``dyn:AnalysisFile`` for the processed CSV, the
four windowed ``dyn:DataSeries`` (time / incident / transmitted /
reflected), and one processed ``dyn:DataSeries`` per calculator
output column.  Per-series metadata (series-type URI, unit,
quantity kind) comes from ``mechanical.shpb.io.series_config``;
provenance (raw-pulse derivation + uncertainty-channel selection)
comes from ``mechanical.shpb.core.stress_strain.SHPB_PROVENANCE_RULES``
via :func:`walk_to_pulses`; gauge / raw / file-context linkage
comes from the wizard state passed in by the caller.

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

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from ..core import SHPB_PROVENANCE_RULES, walk_to_pulses
from .series_config import (
    get_series_metadata,
    get_windowed_series_metadata,
)

logger = logging.getLogger(__name__)


def _add_data_series(
    g: Graph,
    writer,
    form_data: Dict[str, Any],
    meta: Dict[str, Any],
    instance_id: str,
) -> URIRef:
    """Create a DataSeries instance and declare its SeriesType.

    Wraps ``writer.create_single_instance`` and adds two SHACL-
    required triples that the form-driven path doesn't emit:
    ``<ref> rdf:type dyn:DataSeries`` (so the instance counts as a
    DataSeries even though its primary type is ``dyn:ProcessedData``)
    and ``<series_type> rdf:type dyn:SeriesType`` (typing for the
    series-type individual itself).

    Parameters
    ----------
    g : rdflib.Graph
        Target graph to populate.
    writer : InstanceWriter
        Writer providing ``create_single_instance`` and the
        ``ns_manager`` used for URI resolution.
    form_data : dict
        Field-keyed dict of triples to add via the form-driven path.
    meta : dict
        Series-type metadata; ``meta['series_type']`` must be the
        full URI of the ``dyn:SeriesType`` individual.
    instance_id : str
        Local-name suffix for the new ``dyn:ProcessedData`` instance.

    Returns
    -------
    URIRef
        The new instance's URI.
    """
    DYN = writer.ns_manager.DYN
    ref = writer.create_single_instance(
        g, form_data, str(DYN.ProcessedData), instance_id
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
    # Lazy gui.parsers import — top-level would close a cycle
    # through gui/__init__ → wizard → results_page → io.
    from ....gui.parsers import rdf_core

    if not results:
        raise ValueError("Calculation results not available")

    ontology_manager = instance_writer.ontology
    ns = instance_writer.ns_manager
    DYN = ns.DYN
    QUDT = ns.QUDT
    g = Graph()
    rdf_core.setup_namespaces(g, ns)

    # Filter BEFORE enumerating so indices match the CSV/parquet column
    # positions written by export_page.py, which drops scalar uncertainty
    # channels via the same `hasattr(v, "__len__")` filter before
    # constructing the DataFrame.  The earlier shape (enumerate over the
    # raw dict, then filter) counted skipped scalars in `idx`, producing
    # off-by-N indices on every array entry past the first scalar.
    csv_col_lookup = {
        k: idx
        for idx, k in enumerate(
            k for k, v in results.items() if hasattr(v, "__len__")
        )
    }
    first_key = next(iter(results))
    n_points = len(results[first_key])

    # ---- Processed AnalysisFile ----
    processed_file_form = {
        str(DYN.hasFilePath): "processed_results.csv",
        str(DYN.hasFileFormat): "csv",
        str(DYN.hasDataPointCount): n_points,
        str(DYN.hasColumnCount): len(results),
    }
    processed_file_ref = instance_writer.create_single_instance(
        g, processed_file_form, str(DYN.AnalysisFile), f"{test_id}_processed_csv"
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
            str(DYN.hasSeriesType): meta["series_type"],
            str(DYN.hasColumnName): series_name,
            str(DYN.hasLegendName): meta["legend_name"],
            str(DYN.hasDataFile): str(processed_file_ref),
            str(DYN.hasDataPointCount): n_points,
            str(DYN.hasProcessingMethod): "Pulse windowing and segmentation",
            str(DYN.hasFilterApplied): False,
        }
        if meta.get("unit"):
            form_data[str(DYN.hasSeriesUnit)] = meta["unit"]
        if meta.get("quantity_kind"):
            form_data[str(DYN.hasQuantityKind)] = meta["quantity_kind"]
        if raw_uri:
            form_data[str(DYN.derivedFrom)] = raw_uri

        gauge_uri = gauge_for_windowed.get(series_name)
        if gauge_uri and meta.get("requires_gauge"):
            form_data[str(DYN.measuredBy)] = gauge_uri

        form_data[str(DYN.hasColumnIndex)] = csv_col_lookup.get(series_name, 0)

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
            str(DYN.hasSeriesType): meta["series_type"],
            str(DYN.hasLegendName): meta["legend_name"],
            str(DYN.hasColumnName): col_name,
            str(DYN.hasDataFile): str(processed_file_ref),
            str(DYN.hasDataPointCount): len(data_array),
            str(DYN.hasProcessingMethod): "SHPB stress-strain calculation",
            str(DYN.hasFilterApplied): False,
        }
        if meta.get("unit"):
            form_data[str(DYN.hasSeriesUnit)] = meta["unit"]
        if meta.get("quantity_kind"):
            form_data[str(DYN.hasQuantityKind)] = meta["quantity_kind"]
        if method:
            form_data[str(DYN.hasAnalysisMethod)] = method

        if len(derived_uris) == 1:
            form_data[str(DYN.derivedFrom)] = derived_uris[0]
        elif len(derived_uris) > 1:
            form_data[str(DYN.derivedFrom)] = derived_uris

        form_data[str(DYN.hasColumnIndex)] = csv_col_lookup.get(col_name, 0)

        ref = _add_data_series(
            g, instance_writer, form_data, meta, f"{test_id}_{col_name}"
        )

        # Relative uncertainty from the calculator becomes a literal
        # on the new series — no QV BNode for relative scalars.
        # SHACL ProcessedDataShape requires values in [0, 1) when present;
        # skip-with-warning on out-of-range values so a propagated rel-unc
        # >= 1 (typically caused by very large strains where the
        # engineering→true correction blows up, or by an upstream
        # uncertainty-input bug) doesn't block the entire export. The
        # calculator's underlying uncertainty bug, if any, is then visible
        # in the warning log without gating the wizard's save path.
        if rule is not None and rule.unc_channel:
            unc_result_key = f"relative_uncertainty_{rule.unc_channel}"
            rel_unc = results.get(unc_result_key, 0.0)
            if isinstance(rel_unc, (int, float)) and rel_unc > 0:
                if rel_unc < 1.0:
                    g.add(
                        (
                            ref,
                            QUDT.relativeStandardUncertainty,
                            Literal(float(rel_unc), datatype=XSD.double),
                        )
                    )
                else:
                    logger.warning(
                        "Skipping qudt:relativeStandardUncertainty on %s — "
                        "propagated value %.3f is outside SHACL-permitted [0, 1). "
                        "This usually indicates a calculator uncertainty-input bug; "
                        "review StressStrainCalculator inputs for unit consistency.",
                        col_name, float(rel_unc),
                    )

        processed_uris[col_name] = str(ref)

    logger.info(
        "Built series graph: %d windowed, %d processed",
        len(windowed_uris),
        len(processed_uris),
    )
    return g, processed_file_uri, windowed_uris, processed_uris
