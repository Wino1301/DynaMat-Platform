"""Tests for the specimen-batch-filter round-trip through ``_run_folder_loader``.

The DQV Setup page resolves its two Specimen Filters checklists into one
``state.batch_uris`` list.  :meth:`CalibrationTTLWriter._write_calibration_config`
pins that list on the run's ``dyn:CalibrationConfig`` BNode as repeated
``dyn:hasSpecimenBatchFilter`` triples, and :func:`_parse_batch_filter`
reads it back so Load / Fork restores the same filter and the reloaded
dataset rediscovers the same tests.

The writer and the parser are exercised against the same graph here — a
round-trip test rather than two mirror-image fixtures, so a predicate
rename on one side fails loudly instead of drifting.

Validates that:
- A written filter parses back to the same set, sorted (triple order in
  an RDF graph is not stable, so the parser sorts to keep a reloaded
  state comparable).
- No filter written -> ``None`` parsed, which both the writer and the
  loader read as "every batch for this material".
- A config BNode that is absent entirely -> ``None`` (a run written
  before the predicate existed must still load).
- ``_reload_dataset`` forwards the parsed filter to the loader as
  ``batch_uris``, and forwards the run's own data-window thresholds —
  which were previously parsed and then dropped, silently re-windowing
  every reloaded run at the loader defaults.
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
    _reload_dataset,
)
from dynamat.models.calibration.io.ttl_writer import CalibrationTTLWriter


@pytest.fixture
def writer(ontology_manager):
    return CalibrationTTLWriter(ontology_manager)


def _round_trip(writer, cfg: dict) -> list[str] | None:
    """Write *cfg* onto a fresh activity, then parse the filter back."""
    graph = Graph()
    writer._ns.setup_graph_namespaces(graph)
    activity = writer._ns.DYN["TestActivity"]
    writer._write_calibration_config(graph, activity, cfg)
    return _parse_batch_filter(graph, activity)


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


class TestReloadDatasetForwarding:
    """``_reload_dataset`` must re-apply every gate the TTL recorded."""

    @pytest.fixture
    def captured(self, monkeypatch):
        """Capture the kwargs ``_reload_dataset`` passes to the loader."""
        calls = {}

        class _FakeLoader:
            def __init__(self, om):
                pass

            def load(self, material_uri, **kwargs):
                calls.update(kwargs)
                calls["material_uri"] = material_uri
                return object()

        import dynamat.ontology.query.calibration_experiment_loader as mod
        monkeypatch.setattr(mod, "CalibrationExperimentLoader", _FakeLoader)
        return calls

    def test_forwards_batch_uris(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None, qa_criteria=None,
            batch_uris=["dyn:BatchA"],
        )
        assert captured["batch_uris"] == ["dyn:BatchA"]

    def test_omits_batch_uris_when_none(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data=None, qm_criteria=None, qa_criteria=None,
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
            qm_criteria=None, qa_criteria=None,
        )
        assert captured["stress_drop_fraction"] == 0.95
        assert captured["min_stress_threshold"] == 15.0
        assert captured["min_strain_threshold"] == 0.001

    def test_partial_window_leaves_rest_at_loader_defaults(self, captured):
        _reload_dataset(
            ontology_manager=None, material_uri="dyn:SS316",
            config_form_data={f"{DYN_NS}hasStressDropFraction": 0.9},
            qm_criteria=None, qa_criteria=None,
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
            qm_criteria=None, qa_criteria=None,
        )
        assert "hasForwardEvalPoints" not in captured
        # ``model`` is always passed (the run's model family); nothing
        # else should be, since no gate was recorded.
        assert set(captured) == {"material_uri", "model"}
