"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_predictions_page``.

``ForwardPredictionsPage`` is Page 10 of the JC-PINN calibration
wizard.  Runs the constitutive ODE solver at a fixed set of
synthetic strain rates spanning the dataset rate envelope and
plots three trajectory views (stress-strain, stress vs time,
adiabatic heating).  Cached predictions feed the Export page's
MAT_224 write.

The compute path drives a torch + scipy ODE solve per rate.  Tests
focus on the surrounding dispatch + state-mutation logic (early
returns, network-resolver fallback, clear behaviour) and skip the
end-to-end solve, which is covered by the JC_PINN.forward.solver
unit tests.

Validates that:
- Construction wires title / subtitle, all widget slots None, plot
  / legend / predictions dicts empty.
- ``_resolve_network`` 4 paths: training_result None → None; single-
  run with ``.network`` attr → returns it directly; ensemble path
  walks ``training_result.median_seed_index`` → ``seed_results[i]``
  → ``training_result.network``; missing ``.training_result`` on
  the seed → None.
- ``_resolve_network`` IndexError on out-of-range median index
  returns None.
- ``_on_compute_predictions`` early returns: no training result →
  "No Results" warning; no dataset → "No Dataset" warning; network
  resolver returns None → "No Network" warning.  Every early
  return surfaces a single warning and aborts without writing to
  ``state.forward_predictions``.
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` clears every plot, resets every legend's range
  to (0, 0), restores the rate-range label placeholder, empties
  the internal predictions cache, and clears
  ``state.forward_predictions``.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QLabel

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_predictions_page import (
    ForwardPredictionsPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ForwardPredictionsPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title(self, page):
        assert page.title() == "Forward Predictions"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_widget_slots_none(self, page):
        # n_eval moved to Page 11 (forward_validation_page); this
        # page reads the value from state at Compute time, no widget
        # slot here anymore.
        for attr in [
            "_target_strain_input", "_rate_step_input", "_T0_input",
            "_rate_range_label", "_compute_btn",
        ]:
            assert getattr(page, attr) is None, f"{attr} not None"

    def test_plot_legend_predictions_dicts_empty(self, page):
        assert page._plots == {}
        assert page._legends == {}
        assert page._predictions == {}


# ============================================================================
# _resolve_n_eval
# ============================================================================

class TestResolveNEval:

    def test_returns_default_when_form_data_none(self, page):
        page.state.calibration_config_form_data = None
        assert page._resolve_n_eval() == 1000

    def test_returns_default_when_key_missing(self, page):
        page.state.calibration_config_form_data = {}
        assert page._resolve_n_eval() == 1000

    def test_returns_pinned_value(self, page):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page.state.calibration_config_form_data = {
            f"{DYN_NS}hasForwardEvalPoints": 2500,
        }
        assert page._resolve_n_eval() == 2500

    def test_returns_default_on_unparseable_value(self, page):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            DYN_NS,
        )
        page.state.calibration_config_form_data = {
            f"{DYN_NS}hasForwardEvalPoints": "not a number",
        }
        assert page._resolve_n_eval() == 1000


# ============================================================================
# _resolve_network
# ============================================================================

class TestResolveNetwork:

    def test_no_training_result_returns_none(self, page, fresh_state):
        assert fresh_state.training_result is None
        assert page._resolve_network() is None

    def test_single_run_returns_network_attr(self, page, fresh_state):
        net = object()  # opaque network handle
        fresh_state.training_result = SimpleNamespace(network=net)
        assert page._resolve_network() is net

    def test_ensemble_walks_to_median_seed_network(self, page, fresh_state):
        # Ensemble path: result has median_seed_index + seed_results;
        # each seed wraps a training_result that holds the network.
        net = object()
        median_tr = SimpleNamespace(network=net)
        median_sr = SimpleNamespace(training_result=median_tr)
        other_sr = SimpleNamespace(training_result=SimpleNamespace(network=object()))
        # Note: no .network attr directly on the ensemble result —
        # forces the hasattr branch to fall through to seed walking.
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=1,
            seed_results=[other_sr, median_sr, other_sr],
        )
        assert page._resolve_network() is net

    def test_ensemble_seed_without_training_result_returns_none(
        self, page, fresh_state,
    ):
        # Seed exists but its training_result attr is missing — the
        # getattr-default returns None which the page surfaces upstream
        # as a warning.
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=0,
            seed_results=[SimpleNamespace()],  # no .training_result
        )
        assert page._resolve_network() is None

    def test_ensemble_index_out_of_range_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            median_seed_index=99, seed_results=[],
        )
        assert page._resolve_network() is None


# ============================================================================
# _on_compute_predictions — early returns
# ============================================================================

class TestOnComputePredictionsEarlyReturns:

    def test_no_training_result_warns(self, page, fresh_state, monkeypatch):
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Results"
        assert fresh_state.forward_predictions is None

    def test_no_dataset_warns(self, page, fresh_state, monkeypatch):
        fresh_state.training_result = SimpleNamespace(network=object())
        # has_dataset returns False — state.dataset is None.
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        assert warnings[0][0] == "No Dataset"
        assert fresh_state.forward_predictions is None

    def test_no_network_warns(self, page, fresh_state, monkeypatch):
        # training_result exists but lacks .network and has no ensemble
        # attrs → resolver returns None → "No Network" warning.
        fresh_state.training_result = SimpleNamespace(jc_params={})
        fresh_state.dataset = SimpleNamespace(
            tests=[SimpleNamespace()],
        )
        warnings: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        page._on_compute_predictions()
        # First match — could be "No Network" if the import-guard path
        # passed.  The import succeeds in this env; assert directly.
        titles = [w[0] for w in warnings]
        assert "No Network" in titles
        assert fresh_state.forward_predictions is None


# ============================================================================
# validatePage
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        assert page.validatePage() is True


# ============================================================================
# _clear_display
# ============================================================================

class TestClearDisplay:

    def test_resets_plots_legends_label_and_predictions(
        self, page, fresh_state,
    ):
        page._plots = {"a": MagicMock(), "b": MagicMock()}
        page._legends = {"a": MagicMock(), "b": MagicMock()}
        page._rate_range_label = QLabel("stale")
        page._predictions = {500: "pred"}
        fresh_state.forward_predictions = {500: "pred"}

        page._clear_display()

        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()
        page._legends["a"].set_range.assert_called_once_with(0.0, 0.0)
        page._legends["b"].set_range.assert_called_once_with(0.0, 0.0)
        assert "Compute Predictions" in page._rate_range_label.text()
        assert page._predictions == {}
        assert fresh_state.forward_predictions is None

    def test_defensive_against_missing_widgets(self, page):
        page._plots = {}
        page._legends = {}
        page._rate_range_label = None
        page._clear_display()  # must not raise
