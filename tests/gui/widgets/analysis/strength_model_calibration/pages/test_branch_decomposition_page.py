"""Tests for ``...pages.branch_decomposition_page``.

``BranchDecompositionPage`` is Page 8 of the Strength-Model
Calibration Wizard: the per-factor view of
``sigma = out_act(f_eps · f_edot · f_temp + delta)``.  The
decomposition itself (`run_battery`) has its own tests; here the
surface under test is the **ensemble model-selection layer added
2026-08-10** — before it, an ensemble run silently decomposed the
median member with no label and no way to pick another.

A decomposition is per-network by construction: the ensemble's median
surface does not factor back into branches (the median of per-member
products is not a product of medians) and dead-unit counts are
properties of one network's weights.  So the page's ensemble contract
is *name the network, offer the members* — not aggregate.

Validates that:
- ``_on_page_ready`` shows the browser group + populates the browser
  on ensembles, hides the group on single-seed runs, and refreshes
  the target label either way.
- ``_update_model_label``: hidden on single-seed; Ensemble row names
  the median member and says why a member stands in; a per-seed row
  names that member plainly; an unresolvable target degrades to a
  placeholder instead of raising.
- ``_on_model_selected`` clears the previous decomposition (tables
  and plots describe one network; carrying them across a member
  switch would mislabel them) and resets the range prompt.
- ``_clear_display`` clears the browser and hides the target label.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QLabel, QWidget

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.branch_decomposition_page import (
    BranchDecompositionPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    SELECTED_MODEL_ENSEMBLE,
    CalibrationState,
)


@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = BranchDecompositionPage(
        state=fresh_state, ontology_manager=ontology_manager,
    )
    qtbot.addWidget(p)
    return p


def _ensemble(fresh_state, tmp_path, selected=SELECTED_MODEL_ENSEMBLE):
    """Two-member ensemble whose median member is seed_2."""
    fresh_state.output_dir = tmp_path
    fresh_state.training_result = SimpleNamespace(
        consensus_params={"A": 200.0},  # marks is_ensemble True
        median_seed_index=1,
        seed_results=[
            SimpleNamespace(output_dir=str(tmp_path / "seed_1")),
            SimpleNamespace(output_dir=str(tmp_path / "seed_2")),
        ],
    )
    fresh_state.selected_model_id = selected


class TestOnPageReady:

    def test_single_seed_hides_the_browser(self, page, fresh_state, tmp_path):
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(network=object())
        page._browser_group = QWidget()
        page._browser = MagicMock()
        page._on_page_ready()
        assert page._browser_group.isHidden()
        page._browser.populate.assert_not_called()

    def test_ensemble_shows_and_populates_the_browser(
        self, page, fresh_state, tmp_path,
    ):
        _ensemble(fresh_state, tmp_path)
        page._browser_group = QWidget()
        page._browser = MagicMock()
        page._on_page_ready()
        assert not page._browser_group.isHidden()
        page._browser.populate.assert_called_once()


class TestUpdateModelLabel:

    def test_hidden_on_single_seed(self, page, fresh_state, tmp_path):
        fresh_state.output_dir = tmp_path
        fresh_state.training_result = SimpleNamespace(network=object())
        page._model_label = QLabel()
        page._update_model_label()
        assert page._model_label.isHidden()

    def test_ensemble_row_names_the_median_member(
        self, page, fresh_state, tmp_path,
    ):
        """The stand-in must be named, not silent — that silence is the
        gap this label exists to close."""
        _ensemble(fresh_state, tmp_path)
        page._model_label = QLabel()
        page._update_model_label()
        assert not page._model_label.isHidden()
        text = page._model_label.text()
        assert "median member (seed_2)" in text
        assert "per-network" in text

    def test_per_seed_row_names_that_member(self, page, fresh_state, tmp_path):
        _ensemble(fresh_state, tmp_path, selected=0)
        page._model_label = QLabel()
        page._update_model_label()
        text = page._model_label.text()
        assert "Decomposing member: seed_1." == text

    def test_unresolvable_target_degrades_to_placeholder(
        self, page, fresh_state, tmp_path,
    ):
        _ensemble(fresh_state, tmp_path)
        fresh_state.training_result.seed_results = []
        page._model_label = QLabel()
        page._update_model_label()  # must not raise
        assert "(unresolved)" in page._model_label.text()


class TestOnModelSelected:

    def test_clears_results_and_resets_the_prompt(self, page, fresh_state):
        page._range_label = QLabel("Swept over the dataset envelope …")
        cleared = []
        page._clear_results = lambda: cleared.append(True)
        page._on_model_selected(0)
        assert cleared
        assert page._range_label.text() == "Click Decompose to populate."


class TestClearDisplay:

    def test_clears_browser_and_hides_the_label(self, page, fresh_state):
        page._browser = MagicMock()
        page._model_label = QLabel("Decomposing member: seed_1.")
        page._model_label.setVisible(True)
        page._clear_display()
        page._browser.clear.assert_called_once()
        assert page._model_label.isHidden()

    def test_defensive_against_missing_widgets(self, page):
        page._browser = None
        page._model_label = None
        page._clear_display()  # must not raise
