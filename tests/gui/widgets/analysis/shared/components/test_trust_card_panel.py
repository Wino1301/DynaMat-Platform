"""Unit tests for dynamat.gui.widgets.analysis.shared.components.trust_card_panel.

``render_trust_card`` populates a ``QVBoxLayout`` with the DQV trust
card display: critical-failure banner (gated on
``result.critical_failure``), header line, fitness chips, diagnostic
chips, and per-stage metric grid groups. Tests use the ``qtbot``
fixture so each constructed layout container gets a QApplication.

Validates that:
- :class:`TrustCardConfig` carries the documented defaults
  (``total_stages=8``, tier palette covering six tier names, fitness
  / diagnostic / critical banner backgrounds).
- ``render_trust_card`` clears the target layout before re-populating
  — calling it twice produces only one card's worth of widgets, not
  two stacked.
- Critical banner is added **only** when
  ``result.critical_failure`` is true; otherwise the layout starts
  with the stages-completed line.
- Header line format: ``"Evaluation: N/M stages completed"``.
- Fitness annotations group renders a ``QGroupBox("Fitness for Purpose")``
  only when at least one annotation is present; same contract for
  diagnostics.
- Metrics are grouped by ``metric.stage`` and rendered in sorted
  stage order; the group title pulls from ``stage_names`` with a
  ``"Stage N"`` fallback.
- ``_tier_color`` returns the configured colour for known tiers and
  falls back to the ``"Failed"`` colour when the tier is unknown.
- ``_format_value`` covers four documented paths: ``skipped=True``
  (with optional reason), float NaN → ``"N/A"``, the ``unit:SEC``
  millisecond conversion (with and without uncertainty), and the
  catch-all ``str(value)``.
- ``effective_tier`` fills an empty ``tier`` with ``"Skipped"`` for
  skipped metrics and ``"Failed"`` otherwise, and ``summarize_tiers``
  tallies through it (empty ``Counter`` for a ``None`` result).
- ``TrustCardConfig.show_stages_line=False`` suppresses the
  stages-completed line — the seam the SHPB export page uses so its
  own verdict header owns the stage count.
- ``load_stage_names`` / ``load_metric_tooltips`` return ``{}`` when
  the graph query raises, and strip the ``Metric_`` URI fragment.

Note: We exercise the rendering via the public ``render_trust_card``
entry but probe the layout's child widgets to pin the contract — the
panel has no public accessor for the children so widget-tree
introspection is the only test seam.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pytest
from PyQt6.QtWidgets import QGroupBox, QLabel, QVBoxLayout, QWidget

from dynamat.gui.widgets.analysis.shared.components.trust_card_panel import (
    TrustCardConfig,
    _format_value,
    _tier_color,
    effective_tier,
    load_metric_tooltips,
    load_stage_names,
    render_trust_card,
    summarize_tiers,
)


# ============================================================================
# Fake MetricsResult / MetricValue surfaces
# ============================================================================

@dataclass
class FakeMetric:
    name: str
    value: object = 0.0
    unit: str = ""
    stage: int = 1
    tier: str = "Pass"
    assessment: str = ""
    skipped: bool = False
    skip_reason: Optional[str] = None
    uncertainty: Optional[float] = None


@dataclass
class FakeResult:
    metrics: Dict[str, FakeMetric] = field(default_factory=dict)
    fitness_annotations: List[str] = field(default_factory=list)
    diagnostic_annotations: List[str] = field(default_factory=list)
    critical_failure: bool = False
    evaluation_stages_completed: int = 0


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def host_layout(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    layout = QVBoxLayout(container)
    return container, layout


def _widgets(layout: QVBoxLayout) -> List[QWidget]:
    """Return the layout's child widgets in order, ignoring spacers."""
    out = []
    for i in range(layout.count()):
        item = layout.itemAt(i)
        w = item.widget() if item is not None else None
        if w is not None:
            out.append(w)
    return out


def _group_titles(layout: QVBoxLayout) -> List[str]:
    return [w.title() for w in _widgets(layout) if isinstance(w, QGroupBox)]


# ============================================================================
# TrustCardConfig defaults
# ============================================================================

class TestConfigDefaults:

    def test_total_stages_default(self):
        assert TrustCardConfig().total_stages == 8

    def test_tier_colors_cover_all_six_documented_tiers(self):
        cfg = TrustCardConfig()
        for tier in ("Pass", "Acceptable", "Failed", "Critical", "Skipped", "Informational"):
            assert tier in cfg.tier_colors

    def test_fitness_chip_bg_default(self):
        assert TrustCardConfig().fitness_chip_bg == "#2e7d32"

    def test_diagnostic_chip_bg_default(self):
        assert TrustCardConfig().diagnostic_chip_bg == "#e65100"

    def test_critical_banner_bg_default(self):
        assert TrustCardConfig().critical_banner_bg == "#c62828"

    def test_tier_colors_default_factory_is_independent_per_instance(self):
        a = TrustCardConfig()
        b = TrustCardConfig()
        a.tier_colors["Pass"] = "#000000"
        assert b.tier_colors["Pass"] != "#000000"


# ============================================================================
# _tier_color helper
# ============================================================================

class TestTierColor:

    def test_known_tier_returns_configured_color(self):
        cfg = TrustCardConfig()
        assert _tier_color(cfg, "Pass") == cfg.tier_colors["Pass"]

    def test_unknown_tier_falls_back_to_failed(self):
        cfg = TrustCardConfig()
        assert _tier_color(cfg, "BogusTier") == cfg.tier_colors["Failed"]

    def test_when_failed_absent_falls_back_to_hardcoded_red(self):
        cfg = TrustCardConfig(tier_colors={})
        # Both "X" and "Failed" miss → hardcoded #c62828
        assert _tier_color(cfg, "Anything") == "#c62828"


# ============================================================================
# _format_value helper
# ============================================================================

class TestFormatValue:

    def test_skipped_returns_skipped_text(self):
        assert _format_value(FakeMetric(name="m", skipped=True)) == "Skipped"

    def test_skipped_includes_reason_when_present(self):
        out = _format_value(FakeMetric(name="m", skipped=True, skip_reason="no data"))
        assert out == "Skipped (no data)"

    def test_nan_returns_n_slash_a(self):
        assert _format_value(FakeMetric(name="m", value=float("nan"))) == "N/A"

    def test_sec_unit_converts_to_milliseconds(self):
        out = _format_value(FakeMetric(name="m", value=0.0125, unit="unit:SEC"))
        # 12.5 ms
        assert "ms" in out
        assert "12.5000" in out

    def test_sec_unit_includes_uncertainty_in_ms(self):
        out = _format_value(
            FakeMetric(name="m", value=0.0125, unit="unit:SEC", uncertainty=0.0001)
        )
        assert "± 0.1000" in out
        assert "ms" in out

    def test_generic_float_four_decimals(self):
        assert _format_value(FakeMetric(name="m", value=1.2345678)) == "1.2346"

    def test_generic_float_with_uncertainty(self):
        out = _format_value(FakeMetric(name="m", value=1.5, uncertainty=0.25))
        assert out == "1.5000 ± 0.2500"

    def test_non_float_uses_str(self):
        assert _format_value(FakeMetric(name="m", value="categorical")) == "categorical"


# ============================================================================
# Rendering: critical banner gating
# ============================================================================

class TestCriticalBanner:

    def test_no_banner_when_critical_false(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(critical_failure=False, evaluation_stages_completed=1),
            stage_names={},
            metric_tooltips={},
        )
        # First widget should be the stages-completed label, not the banner.
        first = _widgets(layout)[0]
        assert "stages completed" in first.text()

    def test_banner_shown_when_critical_true(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(critical_failure=True, evaluation_stages_completed=2),
            stage_names={},
            metric_tooltips={},
        )
        first = _widgets(layout)[0]
        assert "CRITICAL FAILURE" in first.text()


# ============================================================================
# Stages line
# ============================================================================

class TestStagesLine:

    def test_default_total_stages(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(evaluation_stages_completed=3),
            stage_names={},
            metric_tooltips={},
        )
        texts = [w.text() for w in _widgets(layout) if isinstance(w, QLabel)]
        assert any("3/8 stages completed" in t for t in texts)

    def test_custom_total_stages(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(evaluation_stages_completed=4),
            stage_names={},
            metric_tooltips={},
            config=TrustCardConfig(total_stages=10),
        )
        texts = [w.text() for w in _widgets(layout) if isinstance(w, QLabel)]
        assert any("4/10 stages completed" in t for t in texts)

    def test_show_stages_line_false_suppresses_it(self, host_layout):
        # Seam used by the SHPB export page, whose verdict header
        # already carries the stage count.
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(evaluation_stages_completed=8),
            stage_names={},
            metric_tooltips={},
            config=TrustCardConfig(show_stages_line=False),
        )
        texts = [w.text() for w in _widgets(layout) if isinstance(w, QLabel)]
        assert not any("stages completed" in t for t in texts)

    def test_show_stages_line_default_is_true(self):
        assert TrustCardConfig().show_stages_line is True


# ============================================================================
# effective_tier / summarize_tiers
# ============================================================================

class TestTierSummary:

    def test_explicit_tier_wins(self):
        assert effective_tier(FakeMetric("A", tier="Acceptable")) == "Acceptable"

    def test_empty_tier_on_skipped_metric_is_skipped(self):
        assert effective_tier(FakeMetric("A", tier="", skipped=True)) == "Skipped"

    def test_empty_tier_on_evaluated_metric_is_failed(self):
        # An evaluated metric the evaluator could not place is a
        # failure, not a silent pass.
        assert effective_tier(FakeMetric("A", tier="", skipped=False)) == "Failed"

    def test_counts_by_tier(self):
        result = FakeResult(metrics={
            "A": FakeMetric("A", tier="Pass"),
            "B": FakeMetric("B", tier="Pass"),
            "C": FakeMetric("C", tier="Failed"),
            "D": FakeMetric("D", tier="", skipped=True),
        })
        counts = summarize_tiers(result)
        assert counts["Pass"] == 2
        assert counts["Failed"] == 1
        assert counts["Skipped"] == 1

    def test_none_result_returns_empty_counter(self):
        assert summarize_tiers(None) == {}

    def test_no_metrics_returns_empty_counter(self):
        assert summarize_tiers(FakeResult()) == {}


# ============================================================================
# Ontology loaders
# ============================================================================

class TestOntologyLoaders:

    class _RaisingGraph:
        def query(self, *_args, **_kwargs):
            raise RuntimeError("graph unavailable")

    def test_stage_names_fall_back_to_empty(self):
        assert load_stage_names(self._RaisingGraph()) == {}

    def test_metric_tooltips_fall_back_to_empty(self):
        assert load_metric_tooltips(self._RaisingGraph()) == {}

    def test_stage_names_from_real_ontology(self, ontology_manager):
        names = load_stage_names(ontology_manager.graph)
        assert names, "ontology defines gui:hasGroupOrder on dqv:Metric"
        assert all(isinstance(k, int) for k in names)

    def test_metric_tooltips_strip_metric_prefix(self, ontology_manager):
        tooltips = load_metric_tooltips(ontology_manager.graph)
        assert tooltips, "ontology defines dqv:Metric individuals"
        assert not any(k.startswith("Metric_") for k in tooltips)


# ============================================================================
# Fitness / diagnostic group gating
# ============================================================================

class TestAnnotationGroups:

    def test_no_fitness_group_when_no_annotations(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(),
            stage_names={},
            metric_tooltips={},
        )
        assert "Fitness for Purpose" not in _group_titles(layout)

    def test_fitness_group_when_any_annotation(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(fitness_annotations=["ValidA"]),
            stage_names={},
            metric_tooltips={},
        )
        assert "Fitness for Purpose" in _group_titles(layout)

    def test_no_diagnostics_group_when_no_annotations(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(),
            stage_names={},
            metric_tooltips={},
        )
        assert "Diagnostics" not in _group_titles(layout)

    def test_diagnostics_group_when_any_annotation(self, host_layout):
        _, layout = host_layout
        render_trust_card(
            layout,
            result=FakeResult(diagnostic_annotations=["FlagX"]),
            stage_names={},
            metric_tooltips={},
        )
        assert "Diagnostics" in _group_titles(layout)


# ============================================================================
# Per-stage metric groups
# ============================================================================

class TestStageGroups:

    def test_metrics_grouped_by_stage_in_sorted_order(self, host_layout):
        _, layout = host_layout
        result = FakeResult(
            metrics={
                "b": FakeMetric(name="b", value=1.0, stage=3),
                "a": FakeMetric(name="a", value=1.0, stage=1),
                "c": FakeMetric(name="c", value=1.0, stage=2),
            }
        )
        render_trust_card(
            layout,
            result=result,
            stage_names={1: "Alpha", 2: "Beta", 3: "Gamma"},
            metric_tooltips={},
        )
        titles = _group_titles(layout)
        assert titles == ["Stage 1: Alpha", "Stage 2: Beta", "Stage 3: Gamma"]

    def test_missing_stage_name_uses_fallback(self, host_layout):
        _, layout = host_layout
        result = FakeResult(metrics={"m": FakeMetric(name="m", stage=7)})
        render_trust_card(
            layout,
            result=result,
            stage_names={},  # no entry for 7
            metric_tooltips={},
        )
        assert "Stage 7: Stage 7" in _group_titles(layout)


# ============================================================================
# Layout clearing on re-render
# ============================================================================

class TestRerender:
    """Calling render twice should clear → repopulate, not stack."""

    def test_second_render_clears_first(self, host_layout, qtbot):
        _, layout = host_layout
        first = FakeResult(fitness_annotations=["A", "B"])
        render_trust_card(layout, result=first, stage_names={}, metric_tooltips={})
        first_count = layout.count()
        # processEvents to settle deleteLater() before the second render
        qtbot.wait(10)

        second = FakeResult(diagnostic_annotations=["X"])
        render_trust_card(layout, result=second, stage_names={}, metric_tooltips={})
        # After the second render the title set should contain Diagnostics only.
        assert _group_titles(layout) == ["Diagnostics"]
        # And the total count should not have grown unboundedly (clear was called).
        assert layout.count() <= first_count + 2
