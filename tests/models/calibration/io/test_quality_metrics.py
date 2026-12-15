"""Tests for dynamat.models.calibration.io.quality_metrics.

``QUALITY_METRICS`` is the one table from assessment-summary keys to the
quality values a card states; every card writer and the run-folder loader
go through it.

Validates that:
- the table maps each key and each metric once, and every metric it names
  is a ``dqv:Metric`` individual of the ontology;
- ``quality_measurements`` keeps the table's order and skips a value that
  is absent or ``None``;
- ``quality_summary`` gives the summary keys back, and leaves out a metric
  outside the table.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import Graph, Namespace, RDF, URIRef

import dynamat
from dynamat.models.calibration.io.quality_metrics import (
    FIT_QUALITY_METRICS,
    QUALITY_METRICS,
    quality_measurements,
    quality_summary,
    validation_measurements,
)

_DYN = "https://dynamat.utep.edu/ontology#"
_DQV = Namespace("http://www.w3.org/ns/dqv#")


class TestTable:

    def test_each_key_and_metric_once(self):
        keys = [key for key, _uri in QUALITY_METRICS]
        uris = [uri for _key, uri in QUALITY_METRICS]
        assert len(set(keys)) == len(keys) == 29
        assert len(set(uris)) == len(uris)

    def test_every_metric_is_declared(self):
        base = Path(dynamat.__file__).parent / "ontology" / "class_individuals"
        g = Graph().parse(base / "jc_calibration_individuals.ttl", format="turtle")
        for _key, uri in QUALITY_METRICS:
            subject = URIRef(_DYN + uri.split(":", 1)[1])
            assert (subject, RDF.type, _DQV.Metric) in g, uri

    def test_fit_metrics_come_first(self):
        # The six every card states, fit and consensus included.
        assert [uri for _key, uri in QUALITY_METRICS[:6]] == [
            "dyn:RMSEMetric", "dyn:NRMSEMetric", "dyn:CCCMetric",
            "dyn:MeanBiasMetric", "dyn:MaxAbsErrorMetric",
            "dyn:ResidualAutocorrDataMetric",
        ]


class TestQualityMeasurements:

    def test_empty_summary_states_nothing(self):
        assert quality_measurements({}) == []

    def test_table_order_whatever_the_summary_order(self):
        summary = {"surface_gate_passed": 1.0, "CCC_median": 0.9, "RMSE_median": 5.0}
        assert quality_measurements(summary) == [
            {"metric_uri": "dyn:RMSEMetric", "value": 5.0},
            {"metric_uri": "dyn:CCCMetric", "value": 0.9},
            {"metric_uri": "dyn:SurfaceGateMetric", "value": 1.0},
        ]

    def test_none_is_not_stated(self):
        # A gate that could not evaluate states no verdict, not a failure.
        metrics = quality_measurements({"RMSE_median": None, "surface_gate_passed": None})
        assert metrics == []

    def test_zero_is_stated(self):
        metrics = quality_measurements({"surface_gate_passed": 0.0})
        assert metrics == [{"metric_uri": "dyn:SurfaceGateMetric", "value": 0.0}]

    def test_other_keys_are_not_stated(self):
        assert quality_measurements({"RMSE_iqr": 1.0, "n_tests": 4}) == []


class TestValidationMeasurements:
    """The fit-quality values over the validation set (H34)."""

    def test_fit_metrics_on_the_set(self):
        summary = {"RMSE_median": 30.0, "CCC_median": 0.8, "RMSE_iqr": 2.0,
                   "n_tests": 3, "surface_gate_passed": 1.0}
        assert validation_measurements(summary, "dyn:R_ValidationSet") == [
            {"metric_uri": "dyn:RMSEMetric", "value": 30.0, "computed_on": "dyn:R_ValidationSet"},
            {"metric_uri": "dyn:CCCMetric", "value": 0.8, "computed_on": "dyn:R_ValidationSet"},
        ]

    @pytest.mark.parametrize("summary", [None, {}])
    def test_nothing_held_out(self, summary):
        assert validation_measurements(summary, "dyn:R_ValidationSet") == []

    def test_the_fit_metrics_lead_the_table(self):
        assert QUALITY_METRICS[:len(FIT_QUALITY_METRICS)] == FIT_QUALITY_METRICS
        assert len(FIT_QUALITY_METRICS) == 6


class TestQualitySummary:

    def test_round_trip(self):
        summary = {key: float(i) for i, (key, _uri) in enumerate(QUALITY_METRICS)}
        values = {m["metric_uri"].split(":", 1)[1]: m["value"]
                  for m in quality_measurements(summary)}
        assert quality_summary(values) == summary

    @pytest.mark.parametrize("name", ["ParamSpreadMetric", "Metric_FBC_Plateau"])
    def test_metric_outside_the_table_left_out(self, name):
        assert quality_summary({name: 0.05, "RMSEMetric": 3.0}) == {"RMSE_median": 3.0}
