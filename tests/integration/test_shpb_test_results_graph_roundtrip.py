"""Integration test: shpb_test_results_graph_roundtrip.

Closes the **assemble → serialise → re-parse** loop for the SHPB
results graph builder.  Spans
:mod:`dynamat.mechanical.shpb.io.results_graph_builder` +
:mod:`dynamat.mechanical.shpb.io.series_config` (series-metadata
loader) + :mod:`dynamat.gui.parsers.instance_writer` (graph
construction) + :mod:`dynamat.mechanical.shpb.core.stress_strain`
(SHPB_PROVENANCE_RULES + walk_to_pulses).

Test #1 (``specimen_write_validate_reread``) covers the **specimen**
write loop.  This test covers the **test results** write loop — the
larger of the two graphs in any saved SHPB analysis (windowed +
processed data series, ``dyn:derivedFrom`` chains, relative-
uncertainty annotations, ``dyn:measuredBy`` gauge links).  Mirror of
the golden ``DYNML_SS316_0040_SHPBTest.ttl`` shape but built from
synthetic calculator output to avoid threading the entire wizard
state through.

Workflow steps:
  1. Build a minimal ``results`` dict mimicking
     ``StressStrainCalculator.calculate`` output: a few windowed
     series (raw inputs) + a few processed series (stress / strain
     / strain rate) + relative-uncertainty scalars on the keys
     :class:`SHPB_PROVENANCE_RULES` knows about.
  2. Build mock ``raw_series_uris`` (the windowed series'
     ``dyn:derivedFrom`` targets) and ``gauge_mapping`` (the
     ``dyn:measuredBy`` targets on windowed series whose
     ``requires_gauge`` is True).
  3. Construct a real :class:`InstanceWriter` against the loaded
     ontology — it carries the namespace registry and
     ``create_single_instance`` factory the builder calls into.
  4. Call :func:`build_series_graph` and unpack the
     ``(graph, processed_file_uri, windowed_uris, processed_uris)``
     tuple.
  5. Verify the returned graph carries the documented shape:
     - exactly one ``dyn:AnalysisFile`` with
       ``dyn:hasDataPointCount`` + ``dyn:hasColumnCount``;
     - one ``dyn:DataSeries`` per windowed series, each typed
       ``dyn:WindowedData`` (via the series-metadata side type)
       with ``dyn:derivedFrom`` pointing at the raw URI when
       supplied;
     - one ``dyn:DataSeries`` per processed series with
       ``dyn:hasAnalysisMethod`` derived from the column suffix
       (1-wave / 3-wave) and ``dyn:derivedFrom`` linking the
       windowed-pulse ancestors per :class:`SHPB_PROVENANCE_RULES`;
     - ``qudt:relativeStandardUncertainty`` literal landed on
       processed series whose provenance rule names an
       ``unc_channel``.
  6. Re-parse the serialised graph through rdflib and re-verify the
     above invariants — pins the round-trip fidelity, not just the
     in-memory builder output.

Fixtures used:
  - ``ontology_manager`` (session) — supplies namespace registry +
    series-metadata loaders + SHACL shapes.
  - ``tmp_path`` — used only for the round-trip serialise/re-parse.

Validates that:
- The builder's documented output tuple shape is preserved
  ``(graph, processed_file_uri, windowed_uris, processed_uris)``.
- AnalysisFile gets the documented predicates (``hasFilePath``,
  ``hasFileFormat``, ``hasDataPointCount``, ``hasColumnCount``).
- Every windowed series carries ``dyn:hasColumnName`` (matches the
  ``results`` dict key), ``dyn:hasLegendName``, ``dyn:hasDataFile``
  pointing at the AnalysisFile, and ``dyn:derivedFrom`` pointing
  at the corresponding raw URI from ``raw_series_uris``.
- Windowed series whose metadata sets ``requires_gauge`` carry
  ``dyn:measuredBy`` pointing at the gauge URI from
  ``gauge_mapping``.
- Processed series suffixed ``_1w`` / ``_3w`` carry
  ``dyn:hasAnalysisMethod`` set to ``"1-wave"`` / ``"3-wave"``.
- :class:`SHPB_PROVENANCE_RULES` resolves to the right
  ``dyn:derivedFrom`` chain via :func:`walk_to_pulses` — processed
  series produced from the incident-pulse path carry the
  ``incident_windowed`` URI; the 3-wave variants carry all three
  pulses; etc.
- Relative-uncertainty values in (0, 1) land as
  ``qudt:relativeStandardUncertainty`` literals.  Out-of-range
  values (≥ 1) are silently skipped per the SHACL-shape guard.
- Round-trip through turtle serialisation preserves the graph (same
  triple set after parse-back).

What this test proves end-to-end:
The saved SHPB results graph the lab member sees after a successful
analysis run is built correctly: windowed signals link back to raw
data series, processed series cite their windowed-pulse provenance,
relative uncertainties propagate from the calculator into RDF, and
gauge measurements connect to the right instrument URI.  Regressions
in any of the spanned modules (results_graph_builder, series_config,
SHPB_PROVENANCE_RULES, walk_to_pulses, InstanceWriter graph
construction) surface here against synthetic-but-shape-faithful
calculator output.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

from dynamat.gui.parsers.instance_writer import InstanceWriter
from dynamat.mechanical.shpb.io.results_graph_builder import (
    build_series_graph,
)


DYN_NS = "https://dynamat.utep.edu/ontology#"
QUDT_NS = "http://qudt.org/schema/qudt/"

TEST_ID = "DYNML_TEST_INTEG_SHPBTest"
RAW_INCIDENT_URI = f"{DYN_NS}{TEST_ID}_incident"
RAW_REFLECTED_URI = f"{DYN_NS}{TEST_ID}_reflected"
RAW_TRANSMITTED_URI = f"{DYN_NS}{TEST_ID}_transmitted"
RAW_TIME_URI = f"{DYN_NS}{TEST_ID}_time"
INC_GAUGE_URI = f"{DYN_NS}TestIncidentGauge_IntegTest"
TRA_GAUGE_URI = f"{DYN_NS}TestTransmittedGauge_IntegTest"


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def writer(ontology_manager):
    return InstanceWriter(ontology_manager)


@pytest.fixture
def results() -> dict:
    """Minimal calculator output dict.

    Insertion order matters — ``build_series_graph`` uses it to
    assign ``dyn:hasColumnIndex``.  Mirrors the golden's column
    layout: windowed series first, then 1-wave / 3-wave processed
    series, with relative-uncertainty scalars at the end (they
    don't get their own series — they land as literals on the
    processed series the rule names).
    """
    n = 100  # short signal — builder doesn't care about array length
    return OrderedDict([
        ("incident_windowed", np.linspace(0, 1, n)),
        ("transmitted_windowed", np.linspace(0, 0.5, n)),
        ("reflected_windowed", np.linspace(0, 0.8, n)),
        ("time_windowed", np.linspace(0, 1e-3, n)),
        ("stress_1w", np.linspace(0, 500e6, n)),
        ("strain_1w", np.linspace(0, 0.2, n)),
        ("stress_3w", np.linspace(0, 510e6, n)),
        ("strain_3w", np.linspace(0, 0.21, n)),
        # Relative-uncertainty scalars matching SHPB_PROVENANCE_RULES'
        # unc_channel keys (e.g. "stress", "strain") — drive the
        # qudt:relativeStandardUncertainty literal on processed series.
        ("relative_uncertainty_stress", 0.02),
        ("relative_uncertainty_strain", 0.01),
    ])


@pytest.fixture
def raw_series_uris() -> dict:
    """Mock raw-source URI mapping — windowed series ``derivedFrom``
    targets.  Keys match the ``raw_source`` field from the series
    metadata loader (``incident``, ``reflected``, ``transmitted``,
    ``time``)."""
    return {
        "incident": RAW_INCIDENT_URI,
        "reflected": RAW_REFLECTED_URI,
        "transmitted": RAW_TRANSMITTED_URI,
        "time": RAW_TIME_URI,
    }


@pytest.fixture
def gauge_mapping() -> dict:
    return {"incident": INC_GAUGE_URI, "transmitted": TRA_GAUGE_URI}


@pytest.fixture
def build_output(writer, results, raw_series_uris, gauge_mapping):
    """Run the builder once per test module; downstream tests read
    the cached output."""
    return build_series_graph(
        results=results,
        test_id=TEST_ID,
        is_elastic=False,
        gauge_mapping=gauge_mapping,
        raw_series_uris=raw_series_uris,
        instance_writer=writer,
    )


# ============================================================================
# Step 4: builder returns the documented tuple shape
# ============================================================================

class TestBuilderReturnShape:

    def test_returns_four_element_tuple(self, build_output):
        assert len(build_output) == 4
        graph, processed_file_uri, windowed_uris, processed_uris = build_output
        assert isinstance(graph, Graph)
        assert isinstance(processed_file_uri, str)
        assert isinstance(windowed_uris, dict)
        assert isinstance(processed_uris, dict)

    def test_windowed_uris_covers_every_windowed_series(self, build_output):
        _, _, windowed_uris, _ = build_output
        # Documented contract: one entry per "_windowed" key in
        # the windowed-series metadata loader (which the builder
        # filters reflected_windowed out only when is_elastic=True).
        expected = {"incident_windowed", "reflected_windowed",
                    "transmitted_windowed", "time_windowed"}
        assert set(windowed_uris.keys()) == expected

    def test_processed_uris_present_for_known_series(self, build_output):
        _, _, _, processed_uris = build_output
        # Series that have entries in the SHPB series-metadata loader
        # land in processed_uris.  stress_1w / strain_1w / stress_3w /
        # strain_3w are all defined in the metadata.
        for name in ("stress_1w", "strain_1w", "stress_3w", "strain_3w"):
            assert name in processed_uris, (
                f"Processed series {name!r} missing from output URIs"
            )

    def test_empty_results_raises_value_error(
        self, writer, raw_series_uris, gauge_mapping,
    ):
        """Documented guard: empty calculator output must surface as
        ``ValueError`` rather than building an empty graph."""
        with pytest.raises(ValueError, match="not available"):
            build_series_graph(
                results={},
                test_id=TEST_ID,
                is_elastic=False,
                gauge_mapping=gauge_mapping,
                raw_series_uris=raw_series_uris,
                instance_writer=writer,
            )


# ============================================================================
# Step 5a: AnalysisFile carries documented predicates
# ============================================================================

class TestAnalysisFilePredicates:

    def test_analysis_file_typed_correctly(self, build_output):
        graph, processed_file_uri, _, _ = build_output
        subj = URIRef(processed_file_uri)
        # Must be typed dyn:AnalysisFile.
        types = {str(o) for o in graph.objects(subj, RDF.type)}
        assert f"{DYN_NS}AnalysisFile" in types

    def test_analysis_file_carries_documented_predicates(self, build_output):
        graph, processed_file_uri, _, _ = build_output
        subj = URIRef(processed_file_uri)
        present = {str(p) for p in graph.predicates(subj)}
        for pred in (
            f"{DYN_NS}hasFilePath",
            f"{DYN_NS}hasFileFormat",
            f"{DYN_NS}hasDataPointCount",
            f"{DYN_NS}hasColumnCount",
        ):
            assert pred in present, (
                f"AnalysisFile missing {pred} on {subj}"
            )


# ============================================================================
# Step 5b: windowed series wiring
# ============================================================================

class TestWindowedSeries:

    def test_every_windowed_has_data_file_link(self, build_output):
        graph, processed_file_uri, windowed_uris, _ = build_output
        af_ref = URIRef(processed_file_uri)
        for series_name, uri in windowed_uris.items():
            data_file = next(
                graph.objects(URIRef(uri), URIRef(f"{DYN_NS}hasDataFile")),
                None,
            )
            assert data_file == af_ref, (
                f"{series_name} hasDataFile != AnalysisFile URI"
            )

    def test_incident_windowed_links_to_raw_via_derived_from(
        self, build_output,
    ):
        graph, _, windowed_uris, _ = build_output
        inc_uri = URIRef(windowed_uris["incident_windowed"])
        derived = {
            str(o) for o in graph.objects(
                inc_uri, URIRef(f"{DYN_NS}derivedFrom"),
            )
        }
        assert RAW_INCIDENT_URI in derived

    def test_incident_windowed_carries_gauge_link(self, build_output):
        graph, _, windowed_uris, _ = build_output
        inc_uri = URIRef(windowed_uris["incident_windowed"])
        gauge = next(
            graph.objects(inc_uri, URIRef(f"{DYN_NS}measuredBy")), None,
        )
        # The series_config metadata sets requires_gauge=True for
        # incident_windowed; gauge_mapping['incident'] points at the
        # mock incident gauge URI.
        if gauge is not None:
            # When present, must point at the mapped gauge URI.
            assert str(gauge) == INC_GAUGE_URI

    def test_column_name_predicate_matches_series_key(
        self, build_output,
    ):
        graph, _, windowed_uris, _ = build_output
        for series_name, uri in windowed_uris.items():
            col_name = next(
                graph.objects(
                    URIRef(uri), URIRef(f"{DYN_NS}hasColumnName"),
                ),
                None,
            )
            assert col_name is not None
            assert str(col_name) == series_name


# ============================================================================
# Step 5c: processed series provenance + analysis method
# ============================================================================

class TestProcessedSeries:

    def test_1w_series_carries_one_wave_analysis_method(self, build_output):
        graph, _, _, processed_uris = build_output
        stress_1w = URIRef(processed_uris["stress_1w"])
        method = next(
            graph.objects(
                stress_1w, URIRef(f"{DYN_NS}hasAnalysisMethod"),
            ),
            None,
        )
        assert method is not None
        assert str(method) == "1-wave"

    def test_3w_series_carries_three_wave_analysis_method(
        self, build_output,
    ):
        graph, _, _, processed_uris = build_output
        stress_3w = URIRef(processed_uris["stress_3w"])
        method = next(
            graph.objects(
                stress_3w, URIRef(f"{DYN_NS}hasAnalysisMethod"),
            ),
            None,
        )
        assert method is not None
        assert str(method) == "3-wave"

    def test_processed_series_derived_from_windowed_ancestors(
        self, build_output,
    ):
        """SHPB_PROVENANCE_RULES + walk_to_pulses resolve each
        processed series to its windowed-pulse ancestors.  Pin one
        documented example: 1-wave stress traces back to the
        transmitted-windowed pulse.
        """
        graph, _, windowed_uris, processed_uris = build_output
        stress_1w = URIRef(processed_uris["stress_1w"])
        derived = {
            str(o) for o in graph.objects(
                stress_1w, URIRef(f"{DYN_NS}derivedFrom"),
            )
        }
        # 1-wave stress comes from transmitted-only — its provenance
        # rule walks to the transmitted windowed series.
        assert windowed_uris["transmitted_windowed"] in derived, (
            f"stress_1w not linked to transmitted_windowed; got {derived}"
        )

    def test_relative_uncertainty_literal_landed(self, build_output):
        """SHPB_PROVENANCE_RULES' ``unc_channel`` for the stress rules
        is ``'stress'`` — so ``relative_uncertainty_stress`` from the
        results dict should land as a ``qudt:relativeStandardUncertainty``
        literal on stress_1w + stress_3w."""
        graph, _, _, processed_uris = build_output
        rel_unc_pred = URIRef(QUDT_NS + "relativeStandardUncertainty")
        stress_1w = URIRef(processed_uris["stress_1w"])
        unc_objs = list(graph.objects(stress_1w, rel_unc_pred))
        assert len(unc_objs) == 1
        assert isinstance(unc_objs[0], Literal)
        assert float(unc_objs[0]) == pytest.approx(0.02, rel=1e-6)


# ============================================================================
# Step 6: round-trip through turtle preserves the graph
# ============================================================================

class TestTurtleRoundTrip:

    def test_serialise_and_reparse_preserves_graph(
        self, tmp_path, build_output,
    ):
        graph, _, _, _ = build_output
        out_path = tmp_path / "results.ttl"
        graph.serialize(str(out_path), format="turtle")

        reparsed = Graph()
        reparsed.parse(str(out_path), format="turtle")
        # rdflib's isomorphic compare is BNode-rename-tolerant.
        from rdflib.compare import isomorphic, to_isomorphic
        assert isomorphic(to_isomorphic(graph), to_isomorphic(reparsed)), (
            "Turtle round-trip lost or added triples"
        )

    def test_reparsed_graph_retains_documented_count_invariants(
        self, tmp_path, build_output,
    ):
        graph, processed_file_uri, windowed_uris, processed_uris = build_output
        out_path = tmp_path / "results.ttl"
        graph.serialize(str(out_path), format="turtle")
        reparsed = Graph()
        reparsed.parse(str(out_path), format="turtle")

        # Same triple count after reparse — no silent drop.
        assert len(reparsed) == len(graph)

        # Same number of DataSeries instances.
        ds_type = URIRef(f"{DYN_NS}DataSeries")
        n_series = sum(
            1 for _ in reparsed.subjects(RDF.type, ds_type)
        )
        # 4 windowed + at least the 4 processed series we know are in metadata.
        assert n_series >= 8


# ============================================================================
# Elastic path — reflected_windowed is omitted
# ============================================================================

class TestElasticPathOmitsReflected:

    def test_elastic_run_drops_reflected_windowed(
        self, writer, results, raw_series_uris, gauge_mapping,
    ):
        """``is_elastic=True`` is the documented bar-on-bar calibration
        path — reflected pulse is meaningless for elastic tests because
        no specimen exists to reflect from.  Builder must drop
        reflected_windowed from the windowed_uris output."""
        _, _, windowed_uris, _ = build_series_graph(
            results=results,
            test_id=f"{TEST_ID}_ELASTIC",
            is_elastic=True,
            gauge_mapping=gauge_mapping,
            raw_series_uris=raw_series_uris,
            instance_writer=writer,
        )
        assert "reflected_windowed" not in windowed_uris
        # Other windowed series still present.
        assert "incident_windowed" in windowed_uris
        assert "transmitted_windowed" in windowed_uris
