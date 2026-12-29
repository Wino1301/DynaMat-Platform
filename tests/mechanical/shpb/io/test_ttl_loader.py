"""Unit tests for dynamat.mechanical.shpb.io.ttl_loader.

``TestTTLLoader`` rebuilds an SHPB analysis state from a
previously-exported SHPB test TTL. Tests load the golden
``DYNML-SS316-0040`` fixture and assert the loader populates the
documented state fields.

It is the **single** TTL→params parser: it lives in the Qt-free
``mechanical`` layer so the wizard's re-analysis path and headless
callers cannot drift apart. The suite pins that property directly —
see :class:`TestLayerDecoupling`.

Validates that:
- :meth:`load` returns ``True`` for the golden fixture, ``False``
  for a missing path; both paths leave the state object usable.
- After a successful load, ``state.test_id`` matches the
  ``dyn:hasTestID`` literal in the TTL.
- ``state.raw_df`` is populated from the linked AnalysisFile path,
  with ``state.csv_file_path`` and ``state.total_samples`` set
  accordingly.
- ``state.column_mapping`` carries the documented signal keys
  (``"time"``, ``"incident"``, ``"transmitted"``).
- ``state.sampling_interval`` is normalised to microseconds via
  the QUDT converter.
- ``state._loaded_from_previous`` flips to ``True`` on success.
- ``state.loaded_test_ttl`` records the loaded file on success and
  stays ``None`` on failure (the export page's edit-vs-new signal).
- ``state.equipment_form_data`` excludes sub-instance link
  predicates (``dyn:hasPulseDetectionParams`` etc.).
- The retired Tukey vocabulary does not resurface: no Tukey key
  reaches ``equipment_form_data`` and the state carries no
  ``tukey_form_data`` / ``tapered_pulses`` attribute.
- ``qudt:QuantityValue`` BNodes are read by the shared
  ``quantity_helpers.extract_quantity_value_dict`` (no private copy on
  the loader), so the dict carries ``'pattern': 'quantity_value'`` like
  every other reader's; ``_is_quality_measurement`` classifies DQV
  BNodes by their rdf:type triple.
- ``_python_value`` converts each documented RDF term shape:
  Literal → Python scalar, QuantityValue BNode → measurement dict,
  URIRef → string.
- ``_get_literal`` returns the Python value for plain literals and
  the numeric value for QuantityValue BNodes.
- The parser stays usable without the GUI: importing it pulls in no
  Qt, and it populates a plain non-GUI object satisfying
  ``SHPBStateLike`` exactly as it does the wizard's state.
- The compatibility re-export at the old GUI path still resolves to
  the same class.
- The alignment reads through ``io.shift_search`` in both schemas: the
  legacy fixture's bounds become the requested box and its results a
  legacy ``state.shift_search``; a record in the 2026-10-16 schema loads
  its box, region and search back equal; no result reaches the equipment
  or alignment form data.
- The export page's consensus exclusions load into the export form data,
  flags as booleans, and never reach the equipment form data.
- All three ``PulseDetectionParams`` are classified — by URI suffix,
  and by the polarity / applied-series fallback, both of which read
  values stored as URIs rather than bare strings.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import pytest
from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.namespace import RDF

from dynamat.gui.widgets.analysis.shpb.state.analysis_state import (
    SHPBAnalysisState,
)
from dynamat.mechanical.shpb.io.ttl_loader import CONSENSUS_EXCLUSION_FIELDS, TestTTLLoader


DYN = Namespace("https://dynamat.utep.edu/ontology#")
DQV = Namespace("http://www.w3.org/ns/dqv#")
QUDT_NS = Namespace("http://qudt.org/schema/qudt/")
UNIT = Namespace("http://qudt.org/vocab/unit/")
PROV_NS = Namespace("http://www.w3.org/ns/prov#")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def loader(qudt_manager, ontology_manager) -> TestTTLLoader:
    return TestTTLLoader(qudt_manager=qudt_manager, ontology_graph=ontology_manager.graph)


@pytest.fixture
def loader_no_qudt(ontology_manager) -> TestTTLLoader:
    return TestTTLLoader(qudt_manager=None, ontology_graph=ontology_manager.graph)


@pytest.fixture
def loaded_state(loader, ss316_0040_test_ttl) -> SHPBAnalysisState:
    state = SHPBAnalysisState()
    success = loader.load(ss316_0040_test_ttl, state)
    assert success is True, "Golden fixture must load cleanly"
    return state


# ============================================================================
# load() — happy + missing-file paths
# ============================================================================

class TestLoadEntryPoint:

    def test_returns_true_on_golden_fixture(self, loader, ss316_0040_test_ttl):
        state = SHPBAnalysisState()
        assert loader.load(ss316_0040_test_ttl, state) is True

    def test_sets_loaded_from_previous(self, loaded_state):
        assert loaded_state._loaded_from_previous is True

    def test_missing_file_returns_false(self, loader, tmp_path):
        state = SHPBAnalysisState()
        assert loader.load(tmp_path / "missing.ttl", state) is False
        # State stays at defaults — loader's failure must not leak.
        assert state._loaded_from_previous is False


# ============================================================================
# Test ID + raw data extraction
# ============================================================================

class TestTestIdAndRawData:

    def test_test_id_populated(self, loaded_state):
        # The fixture's hasTestID literal is "DYNML_SS316_0040_SHPBTest"
        assert loaded_state.test_id == "DYNML_SS316_0040_SHPBTest"

    def test_raw_df_loaded(self, loaded_state):
        assert loaded_state.raw_df is not None
        assert not loaded_state.raw_df.empty

    def test_csv_file_path_set(self, loaded_state):
        assert loaded_state.csv_file_path is not None
        assert loaded_state.csv_file_path.exists()

    def test_total_samples_matches_dataframe(self, loaded_state):
        assert loaded_state.total_samples == len(loaded_state.raw_df)

    def test_column_mapping_carries_three_signal_keys(self, loaded_state):
        # The fixture has Time / IncidentPulse / TransmittedPulse RawSignal nodes
        assert "time" in loaded_state.column_mapping
        assert "incident" in loaded_state.column_mapping
        assert "transmitted" in loaded_state.column_mapping

    def test_sampling_interval_in_microseconds(self, loaded_state):
        # Loader converts to μs via QUDTConverter
        assert loaded_state.sampling_interval is not None
        # SHPB sampling is typically sub-millisecond — sanity check the
        # converted value is in the expected μs ballpark.
        assert 0 < loaded_state.sampling_interval < 1000


# ============================================================================
# Equipment / Export form data
# ============================================================================

class TestEquipmentFormData:

    def test_equipment_form_data_populated(self, loaded_state):
        assert loaded_state.equipment_form_data is not None
        assert len(loaded_state.equipment_form_data) > 0

    def test_equipment_excludes_sub_instance_links(self, loaded_state):
        # hasPulseDetectionParams / hasAlignmentParams / hasScienceTrustCard
        # are sub-instance links and must NOT appear in equipment_form_data.
        excluded = {
            "https://dynamat.utep.edu/ontology#hasPulseDetectionParams",
            "https://dynamat.utep.edu/ontology#hasAlignmentParams",
            "https://dynamat.utep.edu/ontology#hasSegmentationParams",
            "https://dynamat.utep.edu/ontology#hasScienceTrustCard",
            "https://dynamat.utep.edu/ontology#hasDataSeries",
            "https://dynamat.utep.edu/ontology#performedOn",
        }
        for key in excluded:
            assert key not in loaded_state.equipment_form_data, (
                f"Sub-instance link {key} leaked into equipment_form_data"
            )

    @pytest.mark.parametrize("local", [
        "hasIncidentDetectionParams", "hasTransmittedDetectionParams",
        "hasReflectedDetectionParams", "hasAnalysisFile", "hasPulseRiseTime",
        "hasAnalysisTimestamp", "hasCreatedBy", "hasCreatedDate",
        "hasModifiedBy", "hasModifiedDate", "hasAppVersion",
    ])
    def test_computed_links_and_stamps_stay_out(self, loaded_state, local):
        # They leaked until 2026-10-13: a re-export then carried the per-pulse
        # detection links, the files, the computed rise time and the old
        # stamps back through the equipment page as if typed there.
        assert f"https://dynamat.utep.edu/ontology#{local}" not in loaded_state.equipment_form_data


    @pytest.mark.parametrize("with_reading", [True, False])
    def test_the_gate_reading_not_the_pulses_velocity(self, loader, with_reading):
        """The form shows what was entered; the analysis determines its own again."""
        graph, test = Graph(), DYN.T1
        for value, role in ((20.0, DYN.MeasuredValue), (19.0, DYN.DeterminedValue)):
            if role == DYN.MeasuredValue and not with_reading:
                continue
            node = BNode()
            graph.add((test, DYN.hasStrikerVelocity, node))
            graph.add((node, RDF.type, QUDT_NS.QuantityValue))
            graph.add((node, RDF.type, role))
            graph.add((node, QUDT_NS.numericValue, Literal(value)))
            graph.add((node, QUDT_NS.unit, UNIT["M-PER-SEC"]))
            if role == DYN.DeterminedValue:
                graph.add((node, PROV_NS.wasGeneratedBy, test))
        graph.add((test, DYN.hasTestDate, Literal("2026-12-15")))
        loader._graph, loader._test_uri = graph, test
        state = SHPBAnalysisState()
        loader._load_equipment_form_data(state)
        held = state.equipment_form_data.get(str(DYN.hasStrikerVelocity))
        assert (held and held["value"]) == (20.0 if with_reading else None)


class TestSegmentationFormData:
    """SegmentationParams was written to the TTL but never read back.

    Before `_load_segmentation_form_data` existed, reopening a test
    left `state.segmentation_form_data` at None, so the wizard
    silently reverted segment length / threshold to the ontology
    defaults, and the hasSegmentationParams BNode leaked into
    equipment_form_data.
    """

    def test_segmentation_form_data_populated(self, loaded_state):
        assert loaded_state.segmentation_form_data is not None
        assert len(loaded_state.segmentation_form_data) > 0

    def test_segment_points_round_trips(self, loaded_state):
        # Fixture has dyn:hasSegmentPoints 25000
        assert loaded_state.segmentation_form_data[
            "https://dynamat.utep.edu/ontology#hasSegmentPoints"
        ] == 25000

    def test_segment_threshold_round_trips(self, loaded_state):
        # Fixture has dyn:hasSegmentThreshold 1e-03
        assert loaded_state.segmentation_form_data[
            "https://dynamat.utep.edu/ontology#hasSegmentThreshold"
        ] == pytest.approx(0.001)

    def test_sign_tolerance_absent_in_pre_existing_ttl(self, loaded_state):
        # The fixture predates dyn:hasSegmentSignTolerance.  Absent is
        # the documented signal for "strict sign floor"; the page maps
        # it to 0.0 rather than the loader inventing a value.
        assert (
            "https://dynamat.utep.edu/ontology#hasSegmentSignTolerance"
            not in loaded_state.segmentation_form_data
        )


class TestAlignmentFormData:

    def test_front_threshold_round_trips(self, loaded_state):
        # Fixture has dyn:hasFrontThreshold 8e-02.  Now that the field
        # is a user input rather than a read-only record, the reload
        # path is what makes a re-run reproduce the original t=0.
        assert loaded_state.alignment_form_data[
            "https://dynamat.utep.edu/ontology#hasFrontThreshold"
        ] == pytest.approx(0.08)

    def test_a_legacy_record_reads_its_box_and_results(self, loaded_state):
        """Schema before 2026-10-16: bounds and results on dyn:AlignmentParams, read through io.shift_search."""
        from dynamat.mechanical.shpb.io import shift_search as SS

        form = loaded_state.alignment_form_data
        assert SS.box_of(form, "transmitted") == (800, 1000) and SS.box_of(form, "reflected") == (-3100, -3000)
        assert not any(key in SS.LEGACY_ALIGNMENT_PROPERTIES for key in form)
        record = loaded_state.shift_search
        assert record.legacy and record.shifts == (1000, -3066) and record.front_index == 4681
        assert loaded_state.loaded_shift_search is record
        assert loaded_state.loaded_alignment_form_data == form

    def test_a_new_schema_record_reads_back(self, loader, ss316_0040_test_ttl, tmp_path):
        """The record the writer writes (2026-10-16) loads into the same form box and ShiftSearch."""
        from dynamat.mechanical.shpb.core.pulse_alignment import EnsembleAlignment, SearchPass
        from dynamat.mechanical.shpb.io import shift_search as SS

        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = DYN["DYNML_SS316_0040_SHPBTest"]
        align = SS.alignment_node(graph, test)
        for prop in SS.LEGACY_ALIGNMENT_PROPERTIES:
            graph.remove((align, URIRef(prop), None))
        p1 = SearchPass((800, 1200), (-3300, -2800), (1, 2), ((1000, -3066), (1004, -3060)))
        p2 = SearchPass((900, 1100), (-3166, -2966), (3, 4), ((1000, -3066), (1001, -3065)))
        record = SS.from_ensemble(EnsembleAlignment(1000, -3066, 3, (900, 1100), (-3166, -2966), (p1, p2)),
                                  ensemble=True, fitness=0.8, front_index=4681, is_elastic=False)
        form = {SS.TRANSMITTED_SHIFT: SS.box_dict(800, 1200), SS.REFLECTED_SHIFT: SS.box_dict(-3300, -2800),
                SS.SHIFT_SEARCH_REGION: SS.REGION_INDIVIDUALS["given"]}
        SS.add_alignment_triples(graph, test_node=test, align_node=align, form=form, search=record,
                                 is_elastic=False, names={"activity": DYN["S"], "pass": DYN["S_pass"],
                                                          "run": DYN["S_run"]})
        ttl = tmp_path / ss316_0040_test_ttl.name
        graph.serialize(ttl, format="turtle")
        state = SHPBAnalysisState()
        assert loader.load(ttl, state) is True
        assert state.shift_search == record
        assert {k: state.alignment_form_data[k] for k in form} == form
        assert not any(key in SS.LEGACY_ALIGNMENT_PROPERTIES for key in state.alignment_form_data)
        # the results and the search link never reach the equipment form
        assert not any(k.endswith(("Shift", "hasShiftSearch", "hasFrontIndex"))
                       for k in state.equipment_form_data)


class TestConsensusExclusions:
    """One flag per consensus a test informs, and their reason (the export page, 2026-12-10)."""

    def test_load_into_the_export_form_data(self, loader, ss316_0040_test_ttl, tmp_path):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = DYN["DYNML_SS316_0040_SHPBTest"]
        stored = {str(DYN.isExcludedFromEchoSpeedConsensus): True,
                  str(DYN.isExcludedFromRiseTimeConsensus): False,
                  str(DYN.hasConsensusExclusionReason): "gauge drift"}
        assert tuple(stored) == CONSENSUS_EXCLUSION_FIELDS
        for prop, value in stored.items():
            graph.add((test, URIRef(prop), Literal(value)))
        ttl = tmp_path / ss316_0040_test_ttl.name
        graph.serialize(ttl, format="turtle")
        state = SHPBAnalysisState()
        assert loader.load(ttl, state) is True
        assert {k: state.export_form_data[k] for k in stored} == stored
        assert not set(stored) & set(state.equipment_form_data)

    def test_absent_when_the_record_has_none(self, loaded_state):
        assert not set(CONSENSUS_EXCLUSION_FIELDS) & set(loaded_state.export_form_data or {})


class TestRetiredVerdict:
    """A record written before 2026-12-28 may hold quality labels and flags; the loader drops them."""

    RETIRED = {str(DQV.hasQualityAnnotation), str(DYN.hasCriticalFailure),
               str(DYN.isAssessmentOverridden), str(DYN.hasOverrideReason)}

    def test_labels_and_flags_reach_no_form(self, loader, ss316_0040_test_ttl, tmp_path):
        graph = Graph().parse(ss316_0040_test_ttl, format="turtle")
        test = DYN["DYNML_SS316_0040_SHPBTest"]
        card = graph.value(test, DYN.hasScienceTrustCard)
        label = BNode()
        for triple in ((card, DYN.hasCriticalFailure, Literal(False)),
                       (card, DQV.hasQualityAnnotation, label),
                       (label, RDF.type, DQV.QualityCertificate),
                       (label, URIRef("http://www.w3.org/ns/oa#hasBody"), DYN.ValidForPlasticFlow),
                       (test, DYN.isAssessmentOverridden, Literal(True)),
                       (test, DYN.hasOverrideReason, Literal("expert"))):
            graph.add(triple)
        ttl = tmp_path / ss316_0040_test_ttl.name
        graph.serialize(ttl, format="turtle")
        state = SHPBAnalysisState()
        assert loader.load(ttl, state) is True
        assert state.metrics_form_data[str(DQV.hasQualityMeasurement)]
        for form in (state.metrics_form_data, state.equipment_form_data, state.export_form_data):
            assert not self.RETIRED & set(form or {})


class TestRetiredTukeyVocabulary:
    """The Tukey subsystem is gone; its vocabulary must not resurface.

    The taper was written to ``state.tapered_pulses``, which nothing
    read, so no analysis output depended on it.  The fixture was
    migrated by ``tools/migrations/migrate_drop_tukey.py``; this pins that the
    loader neither looks for the predicate nor leaks it into another
    form-data dict if an un-migrated file still carries it.
    """

    def test_no_tukey_key_in_equipment_form_data(self, loaded_state):
        assert not [
            k for k in (loaded_state.equipment_form_data or {})
            if "Tukey" in k
        ]

    def test_state_has_no_tukey_attributes(self, loaded_state):
        assert not hasattr(loaded_state, "tukey_form_data")
        assert not hasattr(loaded_state, "tapered_pulses")


# ============================================================================
# Helper extractors — synthetic graph fixtures
# ============================================================================

@pytest.fixture
def synthetic_graph():
    """Hand-built graph with one QuantityValue BNode and one QualityMeasurement
    BNode, used to exercise the helper extractors directly."""
    g = Graph()
    g.bind("qudt", QUDT_NS)
    g.bind("dyn", DYN)

    qv = BNode()
    g.add((qv, RDF.type, QUDT_NS.QuantityValue))
    g.add((qv, QUDT_NS.numericValue, Literal(6.34)))
    g.add((qv, QUDT_NS.unit, UNIT.MilliM))
    g.add((qv, QUDT_NS.hasQuantityKind, Namespace(
        "http://qudt.org/vocab/quantitykind/"
    ).Length))
    g.add((qv, QUDT_NS.standardUncertainty, Literal(0.05)))

    dqv_metric = BNode()
    DQV = Namespace("http://www.w3.org/ns/dqv#")
    g.add((dqv_metric, RDF.type, DQV.QualityMeasurement))
    g.add((dqv_metric, DQV.isMeasurementOf, DYN.SomeMetric))
    g.add((dqv_metric, DQV.value, Literal(0.85)))

    return g, qv, dqv_metric


class TestHelperExtractors:

    def test_quantity_value_read_by_the_shared_reader(self):
        """Single source: the loader keeps no private QV reader."""
        from dynamat.mechanical.shpb.io import ttl_loader
        from dynamat.ontology.query import quantity_helpers

        assert ttl_loader.extract_quantity_value_dict is (
            quantity_helpers.extract_quantity_value_dict
        )
        assert not hasattr(ttl_loader.TestTTLLoader, "_extract_quantity_value")
        assert not hasattr(ttl_loader.TestTTLLoader, "_is_quantity_value")

    def test_quantity_value_full(self, loader_no_qudt, synthetic_graph):
        g, qv, _ = synthetic_graph
        loader_no_qudt._graph = g
        out = loader_no_qudt._python_value(qv)
        assert out["pattern"] == "quantity_value"
        assert out["value"] == pytest.approx(6.34)
        assert out["unit"] == "http://qudt.org/vocab/unit/MilliM"
        assert "reference_unit" not in out
        assert out["quantity_kind"] == "http://qudt.org/vocab/quantitykind/Length"
        assert out["uncertainty"] == pytest.approx(0.05)

    def test_unrelated_bnode_is_not_a_measurement(self, loader_no_qudt, synthetic_graph):
        g, _, _ = synthetic_graph
        loader_no_qudt._graph = g
        # A BNode with no rdf:type qudt:QuantityValue falls through to str().
        node = BNode()
        assert loader_no_qudt._python_value(node) == str(node)

    def test_is_quality_measurement_true(self, loader_no_qudt, synthetic_graph):
        g, _, dqv = synthetic_graph
        loader_no_qudt._graph = g
        assert loader_no_qudt._is_quality_measurement(dqv) is True

    def test_extract_quality_measurement(self, loader_no_qudt, synthetic_graph):
        g, _, dqv = synthetic_graph
        loader_no_qudt._graph = g
        out = loader_no_qudt._extract_quality_measurement(dqv)
        assert out["pattern"] == "quality_measurement"
        assert out["metric"] == "https://dynamat.utep.edu/ontology#SomeMetric"
        assert out["value"] == pytest.approx(0.85)

    def test_quality_measurement_round_trips_its_sample_range(self, loader_no_qudt):
        """Written by rdf_core, read back to the dict it was written from: a re-save keeps it (H49)."""
        from dynamat.gui.parsers import rdf_core

        written = {"pattern": "quality_measurement", "metric": "https://dynamat.utep.edu/ontology#Metric_E_bal",
                   "value": 1.125671, "computed_on": "https://dynamat.utep.edu/ontology#T1",
                   "start_index": 4802, "end_index": 19002}
        g = Graph()
        bnode = rdf_core.create_quality_measurement(g, written)
        loader_no_qudt._graph = g
        assert loader_no_qudt._extract_quality_measurement(bnode) == written


# ============================================================================
# _python_value dispatch
# ============================================================================

class TestPythonValueDispatch:

    def test_literal_to_scalar(self, loader_no_qudt):
        loader_no_qudt._graph = Graph()
        assert loader_no_qudt._python_value(Literal(3.14)) == pytest.approx(3.14)

    def test_literal_string(self, loader_no_qudt):
        loader_no_qudt._graph = Graph()
        assert loader_no_qudt._python_value(Literal("hello")) == "hello"

    def test_uriref_to_str(self, loader_no_qudt):
        loader_no_qudt._graph = Graph()
        out = loader_no_qudt._python_value(URIRef("https://example/X"))
        assert out == "https://example/X"

    def test_quantity_value_bnode_to_dict(self, loader_no_qudt, synthetic_graph):
        g, qv, _ = synthetic_graph
        loader_no_qudt._graph = g
        out = loader_no_qudt._python_value(qv)
        assert isinstance(out, dict)
        assert out["value"] == pytest.approx(6.34)

    def test_quality_measurement_bnode_to_dict(self, loader_no_qudt, synthetic_graph):
        g, _, dqv = synthetic_graph
        loader_no_qudt._graph = g
        out = loader_no_qudt._python_value(dqv)
        assert isinstance(out, dict)
        assert out["pattern"] == "quality_measurement"


# ============================================================================
# _get_literal — pulls through QV BNode
# ============================================================================

class TestGetLiteral:

    def test_plain_literal_returns_python_value(self, loader_no_qudt):
        g = Graph()
        subj = URIRef("http://x/s")
        pred = URIRef("http://x/p")
        g.add((subj, pred, Literal(42)))
        loader_no_qudt._graph = g
        assert loader_no_qudt._get_literal(subj, pred) == 42

    def test_quantity_value_bnode_returns_numeric(self, loader_no_qudt):
        g = Graph()
        subj = URIRef("http://x/s")
        pred = URIRef("http://x/p")
        qv = BNode()
        g.add((subj, pred, qv))
        g.add((qv, RDF.type, QUDT_NS.QuantityValue))
        g.add((qv, QUDT_NS.numericValue, Literal(99.9)))
        loader_no_qudt._graph = g
        assert loader_no_qudt._get_literal(subj, pred) == pytest.approx(99.9)

    def test_missing_predicate_returns_none(self, loader_no_qudt):
        g = Graph()
        loader_no_qudt._graph = g
        assert loader_no_qudt._get_literal(
            URIRef("http://x/s"), URIRef("http://x/p"),
        ) is None


# ============================================================================
# Layer decoupling — the property the move exists to guarantee
# ============================================================================

@dataclass
class _HeadlessState:
    """A non-GUI :class:`SHPBStateLike` implementation.

    Mirrors ``SHPBAnalysisState``'s field defaults without importing it, so
    a regression that reintroduces a hard dependency on the wizard's state
    class fails here rather than at the first headless call site.
    """

    raw_df: Optional[Any] = None
    csv_file_path: Optional[Path] = None
    total_samples: Optional[int] = None
    column_mapping: dict = field(default_factory=dict)
    gauge_mapping: dict = field(default_factory=dict)
    sampling_interval: Optional[float] = None
    raw_file_metadata: Optional[dict] = None
    daq_config: Optional[dict] = None
    equipment_form_data: Optional[dict] = None
    detection_form_data: dict = field(default_factory=dict)
    segmentation_form_data: Optional[dict] = None
    alignment_form_data: Optional[dict] = None
    loaded_alignment_form_data: Optional[dict] = None
    shift_search: Optional[Any] = None
    loaded_shift_search: Optional[Any] = None
    metrics_form_data: Optional[dict] = None
    equilibrium_form_data: Optional[dict] = None
    export_form_data: Optional[dict] = None
    test_id: Optional[str] = None
    _loaded_from_previous: bool = False
    loaded_test_ttl: Optional[Path] = None


class TestLayerDecoupling:
    """The parser must stay usable with no GUI in the picture."""

    def test_canonical_import_pulls_in_no_qt(self):
        # Importing in a subprocess so a Qt import from an earlier test in
        # the same session cannot mask a regression here.
        code = (
            "import sys; "
            "import dynamat.mechanical.shpb.io.ttl_loader; "
            "print([m for m in sys.modules if m.startswith('PyQt')])"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
        )
        assert result.stdout.strip().endswith("[]"), (
            f"canonical parser import pulled in Qt: {result.stdout.strip()}"
        )

    def test_populates_a_non_gui_state(self, loader, ss316_0040_test_ttl):
        state = _HeadlessState()
        assert loader.load(ss316_0040_test_ttl, state) is True
        assert state._loaded_from_previous is True
        assert state.test_id
        assert state.column_mapping

    def test_non_gui_state_matches_wizard_state(self, loader, ss316_0040_test_ttl):
        """Both implementations must come back with identical parsed values."""
        headless, wizard = _HeadlessState(), SHPBAnalysisState()
        assert loader.load(ss316_0040_test_ttl, headless) is True
        assert loader.load(ss316_0040_test_ttl, wizard) is True

        for attr in (
            "test_id", "column_mapping", "gauge_mapping", "sampling_interval",
            "total_samples", "equipment_form_data", "detection_form_data",
            "segmentation_form_data", "alignment_form_data", "export_form_data",
        ):
            assert getattr(headless, attr) == getattr(wizard, attr), (
                f"{attr} differs between headless and wizard state"
            )


class TestCompatibilityReExport:
    """The old GUI import path is kept as a re-export."""

    def test_old_path_is_the_same_class(self):
        from dynamat.gui.widgets.analysis.shpb.state.test_ttl_loader import (
            TestTTLLoader as ViaOldPath,
        )
        assert ViaOldPath is TestTTLLoader

    def test_package_export_is_the_same_class(self):
        from dynamat.mechanical.shpb.io import TestTTLLoader as ViaPackage
        assert ViaPackage is TestTTLLoader


# ============================================================================
# PulseDetectionParams classification
# ============================================================================

def _detect_graph(uri_local: str, polarity: str, applied: str) -> Graph:
    """One PulseDetectionParams node, spelled the way the exporter writes it."""
    g = Graph()
    node = URIRef(f"{DYN}{uri_local}")
    g.add((node, RDF.type, DYN.PulseDetectionParams))
    g.add((node, DYN.hasDetectionPolarity, DYN[polarity]))
    g.add((node, DYN.appliedToSeries, DYN[applied]))
    return g


class TestDetectionParamsClassification:
    """All three sets must be recovered.

    Regression: the suffix match looked for `_inc_detect` while the
    exporter writes `_incident_detect`, and the polarity fallback compared
    against `"compressive"` while the TTL stores `dyn:CompressivePolarity`.
    Both always failed, so only the transmitted set survived and the other
    two silently reverted to ontology defaults on re-analysis.
    """

    def test_golden_fixture_yields_all_three(self, loaded_state):
        assert set(loaded_state.detection_form_data) == {
            "incident", "transmitted", "reflected",
        }

    @pytest.mark.parametrize("suffix,expected", [
        ("_incident_detect", "incident"),
        ("_transmitted_detect", "transmitted"),
        ("_reflected_detect", "reflected"),
        # Abbreviated spellings kept for TTLs predating the long form.
        ("_inc_detect", "incident"),
        ("_trs_detect", "transmitted"),
        ("_ref_detect", "reflected"),
    ])
    def test_uri_suffix_routes(self, loader_no_qudt, suffix, expected):
        assert loader_no_qudt._classify_detection(
            f"https://dynamat.utep.edu/ontology#SomeTest{suffix}", {},
        ) == expected

    def test_long_suffix_is_not_shadowed_by_abbreviated(self, loader_no_qudt):
        # `_incident_detect` must not be captured by the `_inc_detect` rule.
        assert loader_no_qudt._classify_detection(
            "https://dynamat.utep.edu/ontology#T_incident_detect", {},
        ) == "incident"

    @pytest.mark.parametrize("polarity,applied,expected", [
        ("CompressivePolarity", "T_incident", "incident"),
        ("CompressivePolarity", "T_transmitted", "transmitted"),
        # The reflected wave is tensile and recorded on the INCIDENT bar,
        # so polarity must be consulted before the applied series.
        ("TensilePolarity", "T_incident", "reflected"),
    ])
    def test_polarity_fallback_reads_uris(
        self, loader_no_qudt, polarity, applied, expected,
    ):
        props = {
            f"{DYN}hasDetectionPolarity": str(DYN[polarity]),
            f"{DYN}appliedToSeries": str(DYN[applied]),
        }
        # No recognisable suffix — force the fallback path.
        assert loader_no_qudt._classify_detection(
            "https://dynamat.utep.edu/ontology#T_unrecognised", props,
        ) == expected

    def test_unclassifiable_returns_none(self, loader_no_qudt):
        assert loader_no_qudt._classify_detection(
            "https://dynamat.utep.edu/ontology#T_mystery", {},
        ) is None

    def test_unclassifiable_node_is_skipped_not_fatal(self, loader_no_qudt):
        state = _HeadlessState()
        loader_no_qudt._graph = _detect_graph("T_mystery", "OddPolarity", "T_odd")
        loader_no_qudt._load_detection_form_data(state)
        assert state.detection_form_data == {}

    def test_local_name_handles_uri_and_plain_string(self, loader_no_qudt):
        assert loader_no_qudt._local_name(
            "https://dynamat.utep.edu/ontology#CompressivePolarity"
        ) == "CompressivePolarity"
        assert loader_no_qudt._local_name("compressive") == "compressive"
        assert loader_no_qudt._local_name(None) == ""


class TestLoadedTestTtl:
    """``loaded_test_ttl`` names the file a successful load read.

    ``_loaded_from_previous`` cannot tell a load apart (the specimen page
    also sets it for "Start New Analysis"), so the export page decides
    edit vs new from this path.
    """

    def test_records_loaded_path(self, loader, ss316_0040_test_ttl):
        state = SHPBAnalysisState()
        assert loader.load(ss316_0040_test_ttl, state) is True
        assert state.loaded_test_ttl == ss316_0040_test_ttl

    def test_records_loaded_path_on_headless_state(self, loader, ss316_0040_test_ttl):
        state = _HeadlessState()
        assert loader.load(ss316_0040_test_ttl, state) is True
        assert state.loaded_test_ttl == ss316_0040_test_ttl

    def test_failed_load_records_nothing(self, loader, tmp_path):
        state = SHPBAnalysisState()
        assert loader.load(tmp_path / "missing.ttl", state) is False
        assert state.loaded_test_ttl is None
