"""Tests for the dataset-selection round-trip through ``_run_folder_loader``.

Two filters decide which tests a run trains on, and both must survive a
Load / Fork / Continue or the reloaded run silently disagrees with the
one on disk:

- **Specimen batch filter.** The DQV Setup page resolves its two
  Specimen Filters checklists into one ``state.batch_uris`` list.
  :meth:`CalibrationTTLWriter._write_calibration_config` pins it on the
  run's ``dyn:CalibrationConfig`` BNode as repeated
  ``dyn:hasSpecimenBatchFilter`` triples; :func:`_parse_batch_filter`
  reads it back and the reloaded dataset rediscovers the same tests.
- **Manual test exclusion.** The Dataset Exploration page's Include
  checkboxes produce ``state.excluded_test_uris``, written as repeated
  ``dyn:hasExcludedTest`` triples and read back by
  :func:`_parse_excluded_tests`.  Unlike the batch filter this narrows
  the *discovered* set rather than the discovery query, so
  ``_reload_dataset`` applies it after the load via
  ``CalibrationDataset.with_exclusions``.

The writer and the parsers are exercised against the same graph here — a
round-trip test rather than two mirror-image fixtures, so a predicate
rename on one side fails loudly instead of drifting.

Validates that:
- A written filter parses back to the same set, sorted (triple order in
  an RDF graph is not stable, so the parser sorts to keep a reloaded
  state comparable).
- No filter written -> ``None`` parsed, which both the writer and the
  loader read as "every batch for this material" / "nothing was
  hand-excluded".
- A config BNode that is absent entirely -> ``None`` (a run written
  before the predicate existed must still load).
- The two predicates do not bleed into each other's parser.
- ``_reload_dataset`` forwards the parsed batch filter to the loader as
  ``batch_uris``, applies the parsed exclusions to the loaded dataset,
  and forwards the run's own data-window thresholds — which were
  previously parsed and then dropped, silently re-windowing every
  reloaded run at the loader defaults.
- The bounds-card pin round-trips: ``_read_used_bounds`` reads the
  model-typed ``dyn:usedJCBounds`` / ``dyn:usedZABounds`` link off the
  activity (``None`` for pre-link runs and for an ensemble that names
  several cards), and ``_reload_dataset``
  forwards it as ``bounds_uri`` so the reloaded dataset carries the
  corridor the run actually trained under, not whatever card is newest
  at reload time.
"""

from __future__ import annotations

import pytest
from rdflib import Graph, URIRef

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    _run_folder_loader,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state._run_folder_loader import (
    _parse_batch_filter,
    _parse_dataset_selection,
    _parse_excluded_tests,
    _parse_validation_set,
    _read_used_bounds,
    _reload_dataset,
)
from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter


@pytest.fixture
def writer(ontology_manager):
    return CalibrationTTLWriter(ontology_manager)


def _write_config(writer, cfg: dict):
    """Write *cfg* onto a fresh activity; return ``(graph, activity_uri)``."""
    graph = Graph()
    writer._ns.setup_graph_namespaces(graph)
    activity = writer._ns.DYN["TestActivity"]
    writer._write_calibration_config(graph, activity, cfg)
    return graph, activity


def _round_trip(writer, cfg: dict) -> list[str] | None:
    """Write *cfg* onto a fresh activity, then parse the batch filter back."""
    return _parse_batch_filter(*_write_config(writer, cfg))


def _round_trip_excluded(writer, cfg: dict) -> list[str] | None:
    """Write *cfg* onto a fresh activity, then parse the exclusions back."""
    return _parse_excluded_tests(*_write_config(writer, cfg))


class TestBatchFilterRoundTrip:

    def test_written_filter_parses_back_sorted(self, writer):
        batches = [f"{DYN_NS}BatchB", f"{DYN_NS}BatchA"]
        assert _round_trip(writer, {"batch_uris": batches}) == sorted(batches)

    def test_single_batch(self, writer):
        result = _round_trip(writer, {"batch_uris": [f"{DYN_NS}BatchOnly"]})
        assert result == [f"{DYN_NS}BatchOnly"]

    def test_prefixed_uris_resolve_to_full(self, writer):
        # The page hands the writer whatever the SPARQL rows carried;
        # prefixed forms must land as full URIs so the parsed value
        # compares equal to the loader's resolved form.
        result = _round_trip(writer, {"batch_uris": ["dyn:BatchP"]})
        assert result == [f"{DYN_NS}BatchP"]

    def test_no_filter_parses_as_none(self, writer):
        assert _round_trip(writer, {}) is None

    def test_empty_list_parses_as_none(self, writer):
        # An empty list means the page's two filters contradicted; the
        # page blocks on it, but if one ever reached the writer it must
        # not emit a filter that reads back as an empty selection.
        assert _round_trip(writer, {"batch_uris": []}) is None

    def test_missing_config_bnode_parses_as_none(self):
        # A run written before dyn:hasCalibrationConfig existed at all.
        graph = Graph()
        activity = URIRef(f"{DYN_NS}TestActivity")
        assert _parse_batch_filter(graph, activity) is None


class TestExcludedTestRoundTrip:
    """``dyn:hasExcludedTest`` — the manual counterpart to the gates."""

    def test_written_exclusions_parse_back_sorted(self, writer):
        tests = [f"{DYN_NS}Test_B", f"{DYN_NS}Test_A"]
        assert _round_trip_excluded(
            writer, {"excluded_test_uris": tests}
        ) == sorted(tests)

    def test_single_exclusion(self, writer):
        result = _round_trip_excluded(
            writer, {"excluded_test_uris": [f"{DYN_NS}Test_Only"]}
        )
        assert result == [f"{DYN_NS}Test_Only"]

    def test_prefixed_uris_resolve_to_full(self, writer):
        # Must land as full URIs so the parsed value compares equal to
        # the ``test_uri`` the loader puts on each TestData.
        result = _round_trip_excluded(writer, {"excluded_test_uris": ["dyn:Test_P"]})
        assert result == [f"{DYN_NS}Test_P"]

    def test_no_exclusions_parses_as_none(self, writer):
        assert _round_trip_excluded(writer, {}) is None

    def test_empty_list_parses_as_none(self, writer):
        assert _round_trip_excluded(writer, {"excluded_test_uris": []}) is None

    def test_missing_config_bnode_parses_as_none(self):
        # A run written before the predicate existed must still load.
        graph = Graph()
        activity = URIRef(f"{DYN_NS}TestActivity")
        assert _parse_excluded_tests(graph, activity) is None

    def test_the_two_filters_do_not_bleed_into_each_other(self, writer):
        """Both predicates hang off the same BNode via one shared reader.

        A copy-paste slip in either parser's local name would make the
        exclusion list read back as the batch filter — which reloads as
        a *discovery* restriction and would drop far more tests than the
        operator ever unchecked.
        """
        graph, activity = _write_config(writer, {
            "batch_uris": [f"{DYN_NS}BatchA"],
            "excluded_test_uris": [f"{DYN_NS}Test_X"],
        })
        assert _parse_batch_filter(graph, activity) == [f"{DYN_NS}BatchA"]
        assert _parse_excluded_tests(graph, activity) == [f"{DYN_NS}Test_X"]


class TestValidationSetRoundTrip:
    """``dyn:hasValidationSet`` — the tests held out to score the card on (H34)."""

    def test_written_set_parses_back_sorted(self, writer):
        tests = [f"{DYN_NS}Test_B", f"{DYN_NS}Test_A"]
        graph, activity = _write_config(writer, {"validation_test_uris": tests})
        assert _parse_validation_set(graph, activity) == sorted(tests)

    def test_the_set_is_a_named_node_of_the_activity(self, writer):
        """The card's measurements name it, so it must not be a blank node."""
        graph, activity = _write_config(
            writer, {"validation_test_uris": [f"{DYN_NS}Test_A"]})
        cfg = graph.value(activity, URIRef(f"{DYN_NS}hasCalibrationConfig"))
        set_uri = graph.value(cfg, URIRef(f"{DYN_NS}hasValidationSet"))
        assert set_uri == URIRef(f"{DYN_NS}TestActivity_ValidationSet")
        assert (set_uri, None, URIRef(f"{DYN_NS}ValidationSet")) in graph

    def test_held_out_tests_are_not_excluded(self, writer):
        graph, activity = _write_config(writer, {
            "excluded_test_uris": [f"{DYN_NS}Test_X"],
            "validation_test_uris": [f"{DYN_NS}Test_V"],
        })
        assert _parse_excluded_tests(graph, activity) == [f"{DYN_NS}Test_X"]
        assert _parse_validation_set(graph, activity) == [f"{DYN_NS}Test_V"]

    def test_no_set_parses_as_none(self, writer):
        for cfg in ({}, {"validation_test_uris": []}):
            graph, activity = _write_config(writer, cfg)
            assert _parse_validation_set(graph, activity) is None
            assert graph.value(predicate=URIRef(f"{DYN_NS}hasValidationSet")) is None

    def test_missing_config_bnode_parses_as_none(self):
        assert _parse_validation_set(Graph(), URIRef(f"{DYN_NS}TestActivity")) is None

    def test_the_selection_carries_it(self, writer):
        graph, activity = _write_config(
            writer, {"validation_test_uris": [f"{DYN_NS}Test_V"]})
        assert _parse_dataset_selection(graph, activity)[3] == [f"{DYN_NS}Test_V"]


class TestReloadDatasetForwarding:
    """``_reload_dataset`` must re-apply every gate the TTL recorded."""

    @pytest.fixture
    def captured(self, monkeypatch):
        """Capture the kwargs ``_reload_dataset`` passes to the loader.

        ``with_exclusions`` calls land in ``calls["_exclusions"]`` — the
        exclusion list is applied to the loaded dataset rather than
        passed to ``load``, so it is not visible among the kwargs.
        """
        calls = {}

        class _FakeDataset:
            def with_exclusions(self, uris):
                calls["_exclusions"] = list(uris)
                calls.setdefault("_order", []).append("exclusions")
                return self

            def with_validation_set(self, uris):
                calls["_validation"] = list(uris)
                calls.setdefault("_order", []).append("validation")
                return self

        class _FakeLoader:
            def __init__(self, om):
                pass

            def load(self, material_uri, **kwargs):
                calls.update(kwargs)
                calls["material_uri"] = material_uri
                return _FakeDataset()

        import dynamat.ontology.query.calibration_experiment_loader as mod
        monkeypatch.setattr(mod, "CalibrationExperimentLoader", _FakeLoader)
        return calls

    def test_applies_excluded_tests_after_the_load(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            excluded_test_uris=[f"{DYN_NS}Test_X"],
        )
        assert captured["_exclusions"] == [f"{DYN_NS}Test_X"]
        # Not a discovery argument — the loader must never see it.
        assert "excluded_test_uris" not in captured

    def test_holds_out_the_validation_set_after_the_exclusions(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            excluded_test_uris=[f"{DYN_NS}Test_X"],
            validation_test_uris=[f"{DYN_NS}Test_V"],
        )
        assert captured["_validation"] == [f"{DYN_NS}Test_V"]
        assert captured["_order"] == ["exclusions", "validation"]
        assert "validation_test_uris" not in captured

    def test_skips_the_validation_pass_when_none_recorded(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
        )
        assert "_validation" not in captured

    def test_skips_exclusion_pass_when_none_recorded(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            excluded_test_uris=None,
        )
        assert "_exclusions" not in captured

    def test_forwards_batch_uris(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            batch_uris=["dyn:BatchA"],
        )
        assert captured["batch_uris"] == ["dyn:BatchA"]

    def test_omits_batch_uris_when_none(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            batch_uris=None,
        )
        assert "batch_uris" not in captured

    def test_forwards_recorded_data_window(self, captured):
        # Regression: config_form_data was accepted and never read, so a
        # loaded run was re-windowed at the loader defaults (0.80/0/0)
        # and its manifest disagreed with the run's own figures.
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data={
                f"{DYN_NS}hasStressDropFraction": 0.95,
                f"{DYN_NS}hasMinStressThreshold": 15.0,
                f"{DYN_NS}hasMinStrainThreshold": 0.001,
            },
            qm_criteria=None,
        )
        assert captured["stress_drop_fraction"] == 0.95
        assert captured["min_stress_threshold"] == 15.0
        assert captured["min_strain_threshold"] == 0.001

    def test_partial_window_leaves_rest_at_loader_defaults(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data={f"{DYN_NS}hasStressDropFraction": 0.9},
            qm_criteria=None,
        )
        assert captured["stress_drop_fraction"] == 0.9
        assert "min_stress_threshold" not in captured
        assert "min_strain_threshold" not in captured

    def test_unrelated_config_keys_are_not_forwarded(self, captured):
        # hasForwardEvalPoints round-trips through the same dict but is
        # not a loader argument.
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data={f"{DYN_NS}hasForwardEvalPoints": 1000},
            qm_criteria=None,
        )
        assert "hasForwardEvalPoints" not in captured
        # ``model`` is always passed (the run's model family); nothing
        # else should be, since no gate was recorded.
        assert set(captured) == {"material_uri", "model"}

    def test_forwards_bounds_pin(self, captured):
        # The recorded dyn:usedJCBounds link must reach the loader, so
        # the reloaded dataset carries the run's own corridor rather
        # than whatever card is newest at reload time.
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            bounds_uri=f"{DYN_NS}SS316_JCBounds_001",
        )
        assert captured["bounds_uri"] == f"{DYN_NS}SS316_JCBounds_001"

    def test_omits_bounds_pin_when_none(self, captured):
        # Runs written before the link existed reload under automatic
        # resolution — no bounds_uri kwarg at all.
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None,
            bounds_uri=None,
        )
        assert "bounds_uri" not in captured


class TestReadUsedBounds:
    """``_read_used_bounds`` — the model-typed bounds link off an activity."""

    def _graph_with(self, predicate_local: str | None):
        graph = Graph()
        activity = URIRef(f"{DYN_NS}TestActivity")
        if predicate_local:
            graph.add((
                activity,
                URIRef(f"{DYN_NS}{predicate_local}"),
                URIRef(f"{DYN_NS}SS316_SomeBounds"),
            ))
        return graph, activity

    def test_reads_jc_link(self):
        graph, activity = self._graph_with("usedJCBounds")
        assert _read_used_bounds(graph, activity) == (
            f"{DYN_NS}SS316_SomeBounds")

    def test_reads_za_link(self):
        graph, activity = self._graph_with("usedZABounds")
        assert _read_used_bounds(graph, activity) == (
            f"{DYN_NS}SS316_SomeBounds")

    def test_missing_link_is_none(self):
        # A run written before the link existed restores as automatic
        # resolution, not an error.
        graph, activity = self._graph_with(None)
        assert _read_used_bounds(graph, activity) is None

    def test_several_links_are_none(self):
        # Merged over members with different cards: its dataset is the
        # first member's, which the caller reads instead.
        graph, activity = self._graph_with("usedJCBounds")
        graph.add((activity, URIRef(f"{DYN_NS}usedJCBounds"),
                   URIRef(f"{DYN_NS}SS316_OtherBounds")))
        assert _read_used_bounds(graph, activity) is None
