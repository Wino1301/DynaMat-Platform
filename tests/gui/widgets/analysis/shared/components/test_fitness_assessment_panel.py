"""Unit tests for dynamat.gui.widgets.analysis.shared.components.fitness_assessment_panel.

``FitnessAssessmentPanel`` owns two QLabels (stages line, critical
banner) and refreshes them from a
``MetricsResult``-shaped object via :meth:`update`. Tests use the
``qtbot`` fixture (pytest-qt) so each test gets a fresh QApplication
and proper teardown.

Validates that:
- :class:`FitnessAssessmentConfig` carries documented defaults
  (total_stages=8, critical message).
- :meth:`FitnessAssessmentPanel.build` instantiates the two labels
  and appends them to the layout in order: stages → banner, with the critical banner hidden by default.
- :meth:`update(None)` resets the panel to its empty state without
  showing the critical banner.
- :meth:`update(result)` formats the stages line as
  ``"<completed>/<total> stages completed"``.
- ``critical_failure=True`` makes the banner visible; ``False`` hides
  it.
- :meth:`update` before :meth:`build` raises ``RuntimeError`` —
  pins the construction contract.
- Custom ``FitnessAssessmentConfig`` round-trips through the texts.
"""

from __future__ import annotations

from dataclasses import dataclass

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

    def test_layout_receives_widgets(self, host_layout):
        _, layout = host_layout
        panel = FitnessAssessmentPanel()
        panel.build(layout)
        assert layout.count() == 2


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
