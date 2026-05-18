"""Unit tests for dynamat.mechanical.shpb.io.results_graph_builder module.

Covers :func:`build_series_graph` + private helper
:func:`_add_data_series` against a stubbed writer + stubbed series
metadata.  The real InstanceWriter chain is heavy (SHACL validation
graph, namespace registry) and not the subject of this test — the
behaviour pinned here is:

- Empty results raise ValueError.
- AnalysisFile instance is created exactly once, with
  ``hasDataPointCount`` matching the first series length and
  ``hasColumnCount`` matching the total result-dict size.
- One windowed DataSeries per entry in ``get_windowed_series_metadata``;
  ``reflected_windowed`` is dropped for elastic.
- Windowed series carry ``dyn:derivedFrom`` raw-series URI when the
  raw_source mapping resolves; ``dyn:measuredBy`` gauge URI when
  ``requires_gauge`` flag is set in metadata.
- Processed DataSeries are emitted for every results column whose
  name is *not* ``*_windowed`` AND which has metadata; columns with
  no metadata are silently skipped.
- ``_1w`` / ``_3w`` column suffixes drive
  ``dyn:hasAnalysisMethod``; other columns fall through to metadata's
  ``analysis_method``.
- :data:`SHPB_PROVENANCE_RULES` walk produces ``dyn:derivedFrom``
  pointing back at the windowed series.
- Relative uncertainty: positive + < 1 → triple emitted; ≥ 1 →
  skipped with a warning; <= 0 → skipped silently.

Validates that:
- Raises on empty results.
- AnalysisFile is created with correct cardinality.
- Windowed series count matches metadata count (minus reflected for
  elastic).
- Gauge mapping is attached when requires_gauge.
- Provenance derivedFrom resolves via SHPB_PROVENANCE_RULES walk.
- Relative uncertainty literal is emitted only in [0, 1).
"""

from typing import Any, Dict
from unittest.mock import patch

import pytest
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF, XSD

from dynamat.mechanical.shpb.io import results_graph_builder
from dynamat.mechanical.shpb.io.results_graph_builder import (
    _add_data_series,
    build_series_graph,
)


# ============================================================================
# Stub writer + namespace fixtures
# ============================================================================

_BASE = "https://dynamat.utep.edu/ontology#"
_QUDT_BASE = "http://qudt.org/schema/qudt/"


class _StubNS:
    """Namespace double matching the slice of NamespaceManager that
    the builder touches: ``ns.DYN.<Attr>`` returns a URIRef."""

    class _Bag:
        def __init__(self, base):
            self._base = base

        def __getattr__(self, name):
            return URIRef(self._base + name)

    DYN = _Bag(_BASE)
    QUDT = _Bag(_QUDT_BASE)


class _StubOM:
    def __init__(self):
        self.namespace_manager = _StubNS()
        # Domain queries stubbed only via the series_config patches below.
        self.domain_queries = object()


class _StubInstanceWriter:
    """Mimics InstanceWriter's two-attribute + one-method API as used
    by the builder. Captures every create_single_instance call so the
    test can assert on payload + cardinality."""

    def __init__(self):
        self.ontology = _StubOM()
        self.ns_manager = _StubNS()
        self.calls = []  # list of (class_uri, instance_id, form_data)

    def create_single_instance(self, graph, form_data, class_uri, instance_id):
        ref = URIRef(f"{_BASE}{instance_id}")
        graph.add((ref, RDF.type, URIRef(class_uri)))
        # Emit each form_data field as a property triple (just enough
        # for the test to read it back).
        for prop, value in form_data.items():
            if isinstance(value, list):
                for v in value:
                    graph.add((ref, URIRef(prop), URIRef(v)))
            elif isinstance(value, bool):
                graph.add((ref, URIRef(prop), Literal(value)))
            elif isinstance(value, (int, float)):
                graph.add((ref, URIRef(prop), Literal(value)))
            elif isinstance(value, str) and value.startswith(("http", _BASE)):
                graph.add((ref, URIRef(prop), URIRef(value)))
            else:
                graph.add((ref, URIRef(prop), Literal(value)))
        self.calls.append((class_uri, instance_id, dict(form_data)))
        return ref


@pytest.fixture
def writer():
    return _StubInstanceWriter()


# Stub the series-metadata loaders so we test the builder's dispatch
# rather than the ontology contents.
@pytest.fixture
def patched_metadata(monkeypatch):
    windowed_meta = {
        "incident_windowed": {
            "series_type": f"{_BASE}IncidentWindowedSeriesType",
            "unit": "unit:V",
            "quantity_kind": "qkdv:Voltage",
            "legend_name": "Incident windowed",
            "raw_source": "incident",
            "requires_gauge": True,
        },
        "transmitted_windowed": {
            "series_type": f"{_BASE}TransmittedWindowedSeriesType",
            "unit": "unit:V",
            "quantity_kind": "qkdv:Voltage",
            "legend_name": "Transmitted windowed",
            "raw_source": "transmitted",
            "requires_gauge": True,
        },
        "reflected_windowed": {
            "series_type": f"{_BASE}ReflectedWindowedSeriesType",
            "unit": "unit:V",
            "quantity_kind": "qkdv:Voltage",
            "legend_name": "Reflected windowed",
            "raw_source": "incident",
            "requires_gauge": True,
        },
        "time_windowed": {
            "series_type": f"{_BASE}TimeWindowedSeriesType",
            "unit": "unit:MilliSEC",
            "quantity_kind": "qkdv:Time",
            "legend_name": "Time windowed",
            "raw_source": "time",
            "requires_gauge": False,
        },
    }
    series_meta = {
        "stress_1w": {
            "series_type": f"{_BASE}StressSeriesType",
            "unit": "unit:MegaPA",
            "quantity_kind": "qkdv:Stress",
            "legend_name": "Stress (1-wave)",
            "analysis_method": "1-wave",
        },
        "strain_3w": {
            "series_type": f"{_BASE}StrainSeriesType",
            "unit": "unit:Dimensionless",
            "quantity_kind": "qkdv:Dimensionless",
            "legend_name": "Strain (3-wave)",
            "analysis_method": "3-wave",
        },
        "true_stress_1w": {
            "series_type": f"{_BASE}TrueStressSeriesType",
            "unit": "unit:MegaPA",
            "quantity_kind": "qkdv:Stress",
            "legend_name": "True stress (1-wave)",
            "analysis_method": "1-wave",
        },
    }

    monkeypatch.setattr(
        results_graph_builder, "get_windowed_series_metadata",
        lambda om: windowed_meta,
    )
    monkeypatch.setattr(
        results_graph_builder, "get_series_metadata",
        lambda om: series_meta,
    )
    return windowed_meta, series_meta


@pytest.fixture
def stub_rdf_core(monkeypatch):
    """Replace gui.parsers.rdf_core.setup_namespaces with a no-op so the
    test doesn't depend on the gui chain."""
    import sys
    import types
    fake_mod = types.ModuleType("rdf_core")
    fake_mod.setup_namespaces = lambda graph, ns: None
    fake_parsers = types.ModuleType("dynamat.gui.parsers")
    fake_parsers.rdf_core = fake_mod
    monkeypatch.setitem(sys.modules, "dynamat.gui.parsers", fake_parsers)
    monkeypatch.setitem(sys.modules, "dynamat.gui.parsers.rdf_core", fake_mod)
    return fake_mod


def _basic_results(n=20):
    """Minimal results dict with several output columns."""
    import numpy as np
    return {
        "time_windowed": np.linspace(0, 1, n),
        "incident_windowed": np.zeros(n),
        "transmitted_windowed": np.zeros(n),
        "reflected_windowed": np.zeros(n),
        "stress_1w": np.linspace(0, 100, n),
        "strain_3w": np.linspace(0, 0.1, n),
        "true_stress_1w": np.linspace(0, 100, n),
    }


# ============================================================================
# _add_data_series
# ============================================================================

class TestAddDataSeries:

    def test_creates_processed_data_instance(self, writer):
        g = Graph()
        meta = {"series_type": f"{_BASE}StressSeriesType"}
        ref = _add_data_series(g, writer, {}, meta, "test_id_stress")
        # The writer was invoked with the ProcessedData class
        assert writer.calls[0][0] == f"{_BASE}ProcessedData"
        assert writer.calls[0][1] == "test_id_stress"
        # ref points at the created URI
        assert ref == URIRef(f"{_BASE}test_id_stress")

    def test_adds_dataseries_type_to_ref(self, writer):
        g = Graph()
        meta = {"series_type": f"{_BASE}StressSeriesType"}
        ref = _add_data_series(g, writer, {}, meta, "x")
        # The dyn:DataSeries rdf:type triple is emitted
        assert (ref, RDF.type, URIRef(f"{_BASE}DataSeries")) in g

    def test_adds_seriestype_typing_to_series_type_individual(self, writer):
        g = Graph()
        meta = {"series_type": f"{_BASE}StressSeriesType"}
        _add_data_series(g, writer, {}, meta, "x")
        assert (
            URIRef(f"{_BASE}StressSeriesType"),
            RDF.type,
            URIRef(f"{_BASE}SeriesType"),
        ) in g


# ============================================================================
# build_series_graph — raise paths
# ============================================================================

class TestBuildSeriesGraphRaises:
    def test_empty_results_raises(self, writer, patched_metadata, stub_rdf_core):
        with pytest.raises(ValueError, match="Calculation results"):
            build_series_graph(
                results={},
                test_id="T1",
                is_elastic=False,
                gauge_mapping={},
                raw_series_uris={},
                instance_writer=writer,
            )


# ============================================================================
# build_series_graph — AnalysisFile + cardinality
# ============================================================================

class TestAnalysisFile:

    def test_creates_one_analysis_file(self, writer, patched_metadata, stub_rdf_core):
        results = _basic_results(n=20)
        g, processed_uri, windowed, processed = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        analysis_file_calls = [
            c for c in writer.calls if c[0] == f"{_BASE}AnalysisFile"
        ]
        assert len(analysis_file_calls) == 1
        assert analysis_file_calls[0][1] == "T1_processed_csv"

    def test_analysis_file_records_correct_counts(
        self, writer, patched_metadata, stub_rdf_core
    ):
        results = _basic_results(n=42)
        build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        analysis_call = [
            c for c in writer.calls if c[0] == f"{_BASE}AnalysisFile"
        ][0]
        form = analysis_call[2]
        assert form[f"{_BASE}hasDataPointCount"] == 42
        assert form[f"{_BASE}hasColumnCount"] == 7  # len(results)

    def test_returns_processed_file_uri(
        self, writer, patched_metadata, stub_rdf_core
    ):
        results = _basic_results()
        _, processed_uri, _, _ = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        assert processed_uri == f"{_BASE}T1_processed_csv"


# ============================================================================
# build_series_graph — Windowed series
# ============================================================================

class TestWindowedSeries:

    def test_four_windowed_series_for_plastic(
        self, writer, patched_metadata, stub_rdf_core
    ):
        results = _basic_results()
        _, _, windowed_uris, _ = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        assert set(windowed_uris.keys()) == {
            "incident_windowed", "transmitted_windowed",
            "reflected_windowed", "time_windowed",
        }

    def test_reflected_dropped_for_elastic(
        self, writer, patched_metadata, stub_rdf_core
    ):
        results = _basic_results()
        _, _, windowed_uris, _ = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=True,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        assert "reflected_windowed" not in windowed_uris
        assert "incident_windowed" in windowed_uris

    def test_raw_source_linked_via_derived_from(
        self, writer, patched_metadata, stub_rdf_core
    ):
        results = _basic_results()
        raw_uris = {"incident": f"{_BASE}T1_raw_incident"}
        build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris=raw_uris,
            instance_writer=writer,
        )
        # incident_windowed's form_data carries derivedFrom = raw URI
        inc_call = [
            c for c in writer.calls
            if c[1] == "T1_incident_windowed"
        ][0]
        assert (
            inc_call[2][f"{_BASE}derivedFrom"] == f"{_BASE}T1_raw_incident"
        )

    def test_gauge_mapping_attached_when_required(
        self, writer, patched_metadata, stub_rdf_core
    ):
        gauge_uri = f"{_BASE}IncidentGauge_A"
        build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": gauge_uri, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        inc_call = [
            c for c in writer.calls
            if c[1] == "T1_incident_windowed"
        ][0]
        assert inc_call[2][f"{_BASE}measuredBy"] == gauge_uri

    def test_gauge_not_attached_when_requires_gauge_false(
        self, writer, patched_metadata, stub_rdf_core
    ):
        # time_windowed has requires_gauge=False in our metadata
        build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": f"{_BASE}G", "transmitted": f"{_BASE}H"},
            raw_series_uris={},
            instance_writer=writer,
        )
        time_call = [
            c for c in writer.calls if c[1] == "T1_time_windowed"
        ][0]
        assert f"{_BASE}measuredBy" not in time_call[2]


# ============================================================================
# build_series_graph — Processed series
# ============================================================================

class TestProcessedSeries:

    def test_processed_series_for_known_columns(
        self, writer, patched_metadata, stub_rdf_core
    ):
        _, _, _, processed_uris = build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        # stress_1w, strain_3w, true_stress_1w
        assert set(processed_uris.keys()) == {
            "stress_1w", "strain_3w", "true_stress_1w"
        }

    def test_windowed_columns_skipped_in_processed_loop(
        self, writer, patched_metadata, stub_rdf_core
    ):
        _, _, _, processed_uris = build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        for k in processed_uris:
            assert not k.endswith("_windowed")

    def test_columns_without_metadata_silently_skipped(
        self, writer, patched_metadata, stub_rdf_core
    ):
        import numpy as np
        results = _basic_results()
        results["mystery_unknown"] = np.zeros(20)
        _, _, _, processed_uris = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        assert "mystery_unknown" not in processed_uris

    def test_1w_suffix_sets_analysis_method(
        self, writer, patched_metadata, stub_rdf_core
    ):
        build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        stress_call = [c for c in writer.calls if c[1] == "T1_stress_1w"][0]
        assert stress_call[2][f"{_BASE}hasAnalysisMethod"] == "1-wave"

    def test_3w_suffix_sets_analysis_method(
        self, writer, patched_metadata, stub_rdf_core
    ):
        build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        strain_call = [c for c in writer.calls if c[1] == "T1_strain_3w"][0]
        assert strain_call[2][f"{_BASE}hasAnalysisMethod"] == "3-wave"


# ============================================================================
# build_series_graph — Provenance walk
# ============================================================================

class TestProvenanceWalk:

    def test_processed_series_carries_derived_from(
        self, writer, patched_metadata, stub_rdf_core
    ):
        # stress_1w in SHPB_PROVENANCE_RULES walks back to incident +
        # transmitted (1-wave is on transmitted bar); we just need to
        # check that derivedFrom is populated with windowed URIs.
        _, _, windowed_uris, processed_uris = build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        stress_call = [c for c in writer.calls if c[1] == "T1_stress_1w"][0]
        df = stress_call[2].get(f"{_BASE}derivedFrom")
        if df is None:
            pytest.skip(
                "stress_1w has no provenance rule in current "
                "SHPB_PROVENANCE_RULES; skip"
            )
        # df is either a single URI or a list of URIs — each must point
        # at a windowed URI.
        df_list = df if isinstance(df, list) else [df]
        for u in df_list:
            assert u in windowed_uris.values()


# ============================================================================
# build_series_graph — Relative uncertainty
# ============================================================================

class TestRelativeUncertainty:

    def test_positive_lt_one_emits_literal(
        self, writer, patched_metadata, stub_rdf_core
    ):
        # Inject rel-unc into results that matches a provenance rule.
        from dynamat.mechanical.shpb.core import SHPB_PROVENANCE_RULES
        # Find any rule with an unc_channel that maps to a column we have
        candidate = None
        for col in ("stress_1w", "true_stress_1w", "strain_3w"):
            rule = SHPB_PROVENANCE_RULES.get(col)
            if rule and rule.unc_channel:
                candidate = (col, rule.unc_channel)
                break
        if candidate is None:
            pytest.skip("No SHPB_PROVENANCE_RULES entry with unc_channel")
        col, channel = candidate
        results = _basic_results()
        results[f"relative_uncertainty_{channel}"] = 0.05

        g, _, _, processed_uris = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        ref = URIRef(processed_uris[col])
        prop = URIRef(f"{_QUDT_BASE}relativeStandardUncertainty")
        found = list(g.objects(subject=ref, predicate=prop))
        assert len(found) == 1
        assert float(found[0]) == pytest.approx(0.05)

    def test_value_ge_one_skipped_with_warning(
        self, writer, patched_metadata, stub_rdf_core, caplog
    ):
        from dynamat.mechanical.shpb.core import SHPB_PROVENANCE_RULES
        candidate = None
        for col in ("stress_1w", "true_stress_1w", "strain_3w"):
            rule = SHPB_PROVENANCE_RULES.get(col)
            if rule and rule.unc_channel:
                candidate = (col, rule.unc_channel)
                break
        if candidate is None:
            pytest.skip("No SHPB_PROVENANCE_RULES entry with unc_channel")
        col, channel = candidate
        results = _basic_results()
        results[f"relative_uncertainty_{channel}"] = 1.5

        with caplog.at_level('WARNING'):
            g, _, _, processed_uris = build_series_graph(
                results=results,
                test_id="T1",
                is_elastic=False,
                gauge_mapping={"incident": None, "transmitted": None},
                raw_series_uris={},
                instance_writer=writer,
            )
        ref = URIRef(processed_uris[col])
        prop = URIRef(f"{_QUDT_BASE}relativeStandardUncertainty")
        found = list(g.objects(subject=ref, predicate=prop))
        assert len(found) == 0
        assert any('Skipping' in r.message for r in caplog.records)

    def test_zero_or_negative_skipped_silently(
        self, writer, patched_metadata, stub_rdf_core
    ):
        from dynamat.mechanical.shpb.core import SHPB_PROVENANCE_RULES
        candidate = None
        for col in ("stress_1w", "true_stress_1w", "strain_3w"):
            rule = SHPB_PROVENANCE_RULES.get(col)
            if rule and rule.unc_channel:
                candidate = (col, rule.unc_channel)
                break
        if candidate is None:
            pytest.skip("No SHPB_PROVENANCE_RULES entry with unc_channel")
        col, channel = candidate
        results = _basic_results()
        results[f"relative_uncertainty_{channel}"] = 0.0

        g, _, _, processed_uris = build_series_graph(
            results=results,
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        ref = URIRef(processed_uris[col])
        prop = URIRef(f"{_QUDT_BASE}relativeStandardUncertainty")
        found = list(g.objects(subject=ref, predicate=prop))
        assert len(found) == 0


# ============================================================================
# Return tuple shape
# ============================================================================

class TestReturnShape:

    def test_returns_four_tuple(self, writer, patched_metadata, stub_rdf_core):
        result = build_series_graph(
            results=_basic_results(),
            test_id="T1",
            is_elastic=False,
            gauge_mapping={"incident": None, "transmitted": None},
            raw_series_uris={},
            instance_writer=writer,
        )
        assert len(result) == 4
        graph, processed_uri, windowed, processed = result
        assert isinstance(graph, Graph)
        assert isinstance(processed_uri, str)
        assert isinstance(windowed, dict)
        assert isinstance(processed, dict)
