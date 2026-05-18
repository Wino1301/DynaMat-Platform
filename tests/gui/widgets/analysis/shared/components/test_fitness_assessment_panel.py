"""Unit tests for dynamat.gui.widgets.analysis.shared.components.fitness_assessment_panel.

``FitnessAssessmentPanel`` owns four QLabels (stages line, critical
banner, fitness chips, diagnostics chips) and refreshes them from a
``MetricsResult``-shaped object via :meth:`update`. Tests use the
``qtbot`` fixture (pytest-qt) so each test gets a fresh QApplication
and proper teardown.

Validates that:
- :class:`FitnessAssessmentConfig` carries documented defaults
  (total_stages=8, critical message, chip colours).
- :meth:`FitnessAssessmentPanel.build` instantiates the four labels
  and appends them to the layout in order: stages → banner → fitness
  → diagnostics, with the critical banner hidden by default.
- :meth:`update(None)` resets the panel to its empty state without
  showing the critical banner.
- :meth:`update(result)` formats the stages line as
  ``"<completed>/<total> stages completed"``.
- ``critical_failure=True`` makes the banner visible; ``False`` hides
  it.
- Each fitness annotation appears in the fitness chip HTML wrapped in
  a span carrying the configured fitness colour; identical contract
  for diagnostic annotations.
- Empty annotation lists render the "No … " placeholders in gray.
- :meth:`update` before :meth:`build` raises ``RuntimeError`` —
  pins the construction contract.
- Custom ``FitnessAssessmentConfig`` round-trips through label text
  and chip colours.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pytest
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from dynamat.gui.widgets.analysis.shared.components.fitness_assessment_panel import (
    FitnessAssessmentConfig,
    FitnessAssessmentPanel,
)


# ============================================================================
# Fake MetricsResult — duck-typed surface only
# ============================================================================

@dataclass
class FakeResult:
    evaluation_stages_completed: int = 0
    critical_failure: bool = False
    fitness_annotations: List[str] = field(default_factory=list)
    diagnostic_annotations: List[str] = field(default_factory=list)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def host_layout(qtbot):
    container = QWidget()
    qtbot.addWidget(container)
    layout = QVBoxLayout(container)
    return container, layout


# ============================================================================
# FitnessAssessmentConfig defaults
# ============================================================================

class TestConfigDefaults:

    def test_total_stages_default(self):
        assert FitnessAssessmentConfig().total_stages == 8

    def test_critical_message_default(self):
        assert "CRITICAL FAILURE" in FitnessAssessmentConfig().critical_message

    def test_fitness_label_default(self):
        assert FitnessAssessmentConfig().fitness_label_text == "Fitness for Purpose:"

    def test_diagnostics_label_default(self):
        assert FitnessAssessmentConfig().diagnostics_label_text == "Diagnostics:"

    def test_fitness_color_default(self):
        # green pass-tier colour
        assert FitnessAssessmentConfig().fitness_color == "#2e7d32"

    def test_diagnostics_color_default(self):
        # orange diagnostic-tier colour
        assert FitnessAssessmentConfig().diagnostics_color == "#e65100"


# ============================================================================
# build() — widget lifecycle
# ============================================================================

class TestBuild:

    def test_build_creates_labels(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        assert panel.stages_label is not None
        assert panel.critical_banner is not None
        assert panel.fitness_label is not None
        assert panel.diagnostics_label is not None

    def test_critical_banner_hidden_initially(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        assert panel.critical_banner.isVisible() is False

    def test_stages_label_default_text_is_placeholder(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        assert panel.stages_label.text() == "--"

    def test_fitness_label_default_text_is_placeholder(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        assert panel.fitness_label.text() == "--"

    def test_layout_receives_widgets(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        # 4 panel widgets + 2 section heading labels = 6 entries added.
        assert layout.count() == 6


# ============================================================================
# update() — empty/None path
# ============================================================================

class TestUpdateEmpty:

    def test_update_none_after_build(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        panel.update(None)
        assert panel.stages_label.text() == "No metrics available"
        assert panel.fitness_label.text() == "--"
        assert panel.diagnostics_label.text() == "--"
        assert panel.critical_banner.isVisible() is False


# ============================================================================
# update() — populated paths
# ============================================================================

class TestUpdatePopulated:

    def test_stages_line_format(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        panel.update(FakeResult(evaluation_stages_completed=5))
        assert panel.stages_label.text() == "5/8 stages completed"

    def test_critical_failure_shows_banner(self, host_layout, qtbot):
        container, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        container.show()
        qtbot.waitExposed(container)
        panel.update(FakeResult(critical_failure=True))
        assert panel.critical_banner.isVisible() is True

    def test_critical_false_keeps_banner_hidden(self, host_layout, qtbot):
        container, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        container.show()
        qtbot.waitExposed(container)
        panel.update(FakeResult(critical_failure=False))
        assert panel.critical_banner.isVisible() is False

    def test_fitness_chip_renders_each_annotation_with_color(self, host_layout):
        _, layout = host_layout
        cfg = FitnessAssessmentConfig(fitness_color="#abcdef")
        panel = FitnessAssessmentPanel(cfg)
        panel.build(layout)
        panel.update(FakeResult(fitness_annotations=["ValidA", "ValidB"]))
        html = panel.fitness_label.text()
        assert "ValidA" in html
        assert "ValidB" in html
        assert "#abcdef" in html

    def test_diagnostic_chip_renders_each_annotation_with_color(self, host_layout):
        _, layout = host_layout
        cfg = FitnessAssessmentConfig(diagnostics_color="#123456")
        panel = FitnessAssessmentPanel(cfg)
        panel.build(layout)
        panel.update(FakeResult(diagnostic_annotations=["FlagX", "FlagY"]))
        html = panel.diagnostics_label.text()
        assert "FlagX" in html
        assert "FlagY" in html
        assert "#123456" in html

    def test_empty_fitness_list_shows_placeholder(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        panel.update(FakeResult(fitness_annotations=[]))
        assert "No fitness annotations" in panel.fitness_label.text()

    def test_empty_diagnostics_list_shows_placeholder(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        panel.update(FakeResult(diagnostic_annotations=[]))
        assert "No diagnostic flags" in panel.diagnostics_label.text()

    def test_none_annotations_treated_as_empty(self, host_layout):
        """``or []`` fallback in the source — None-typed annotations
        should not crash and should render the placeholder."""
        @dataclass
        class NoneAnno:
            evaluation_stages_completed: int = 0
            critical_failure: bool = False
            fitness_annotations: object = None
            diagnostic_annotations: object = None

        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        panel.update(NoneAnno())
        assert "No fitness annotations" in panel.fitness_label.text()
        assert "No diagnostic flags" in panel.diagnostics_label.text()


# ============================================================================
# update() — lifecycle guard
# ============================================================================

class TestLifecycleGuard:

    def test_update_before_build_raises(self):
        panel = FitnessAssessmentPanel()
        with pytest.raises(RuntimeError, match="build"):
            panel.update(FakeResult())


# ============================================================================
# Custom config round-trip
# ============================================================================

class TestCustomConfig:

    def test_total_stages_override(self, host_layout):
        _, layout = host_layout
        cfg = FitnessAssessmentConfig(total_stages=12)
        panel = FitnessAssessmentPanel(cfg)
        panel.build(layout)
        panel.update(FakeResult(evaluation_stages_completed=7))
        assert panel.stages_label.text() == "7/12 stages completed"

    def test_custom_critical_message(self, host_layout):
        _, layout = host_layout
        cfg = FitnessAssessmentConfig(critical_message="BAD")
        panel = FitnessAssessmentPanel(cfg)
        panel.build(layout)
        assert panel.critical_banner.text() == "BAD"

    def test_custom_fitness_label_text(self, host_layout):
        _, layout = host_layout
        cfg = FitnessAssessmentConfig(fitness_label_text="Quality:")
        panel = FitnessAssessmentPanel(cfg)
        panel.build(layout)
        # The label heading is the second-to-last addWidget at index 2
        # (stages, banner, heading-label, fitness, heading-label, diagnostics).
        # We only assert that the heading exists in the layout.
        texts = [
            layout.itemAt(i).widget().text()
            for i in range(layout.count())
            if layout.itemAt(i).widget() is not None
        ]
        assert "Quality:" in texts


# ============================================================================
# Chip helper
# ============================================================================

class TestChipHelper:

    def test_chip_wraps_text_in_span(self):
        out = FitnessAssessmentPanel._chip("hello", "#abcdef")
        assert out.startswith("<span")
        assert "#abcdef" in out
        assert "hello" in out
        assert "</span>" in out
