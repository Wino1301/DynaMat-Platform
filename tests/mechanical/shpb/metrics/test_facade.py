"""Facade tests for dynamat.mechanical.shpb.metrics.__init__.

The ``metrics`` subpackage implements the multi-stage DQV trust-card
scoring pipeline.  Its ``__init__`` re-exports five symbols (two
evaluators + three dataclasses) from two sibling modules.

Validates that:
- ``__all__`` exposes exactly the five documented public symbols.
- ``evaluate_all`` / ``evaluate_elastic`` resolve to the
  orchestration bodies in ``evaluator``.
- ``MetricsResult`` / ``MetricValue`` / ``ScienceWindow`` resolve to
  ``dataclasses``.
- ``thresholds`` (which carries ``TAYLOR_QUINNEY_BETA`` + the
  ``Assessment`` NamedTuple) is NOT re-exported at the facade — its
  contents are deeper-path implementation detail consumed by the
  stage modules, not the public API.
"""

from __future__ import annotations

from dynamat.mechanical.shpb import metrics
from dynamat.mechanical.shpb.metrics import dataclasses as metrics_dataclasses
from dynamat.mechanical.shpb.metrics import evaluator


# ============================================================================
# __all__ contract
# ============================================================================

_EXPECTED_ALL = {
    "evaluate_all",
    "evaluate_elastic",
    "MetricsResult",
    "MetricValue",
    "ScienceWindow",
}


class TestPackageAll:
    """``__all__`` is the documented public surface."""

    def test_all_matches_documented_public_api(self):
        assert set(metrics.__all__) == _EXPECTED_ALL

    def test_all_has_five_entries(self):
        assert len(metrics.__all__) == 5

    def test_all_has_no_duplicates(self):
        assert len(metrics.__all__) == len(set(metrics.__all__))


# ============================================================================
# Evaluator re-export identity
# ============================================================================

class TestEvaluatorReExportIdentity:
    """``evaluate_all`` / ``evaluate_elastic`` live in ``evaluator``."""

    def test_evaluate_all_resolves_to_evaluator_module(self):
        assert metrics.evaluate_all is evaluator.evaluate_all

    def test_evaluate_elastic_resolves_to_evaluator_module(self):
        assert metrics.evaluate_elastic is evaluator.evaluate_elastic


# ============================================================================
# Dataclass re-export identity
# ============================================================================

class TestDataclassReExportIdentity:
    """The three result/metric dataclasses live in ``dataclasses``."""

    def test_metrics_result_resolves_to_dataclasses_module(self):
        assert metrics.MetricsResult is metrics_dataclasses.MetricsResult

    def test_metric_value_resolves_to_dataclasses_module(self):
        assert metrics.MetricValue is metrics_dataclasses.MetricValue

    def test_science_window_resolves_to_dataclasses_module(self):
        assert metrics.ScienceWindow is metrics_dataclasses.ScienceWindow


# ============================================================================
# Narrow-facade contract: thresholds + stage modules stay scoped
# ============================================================================

class TestNarrowFacadeContract:
    """``thresholds`` and stage modules are NOT flattened onto the facade."""

    def test_assessment_not_at_facade(self):
        assert "Assessment" not in metrics.__all__

    def test_taylor_quinney_beta_not_at_facade(self):
        assert "TAYLOR_QUINNEY_BETA" not in metrics.__all__

    def test_no_stage_n_functions_at_facade(self):
        # Stage modules are reached via metrics.stage_N_* paths,
        # not flattened — keeps the public surface minimal.
        leaked = [name for name in metrics.__all__ if name.startswith("stage_")]
        assert leaked == []
