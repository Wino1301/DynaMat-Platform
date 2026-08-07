"""Tests for the renamed Model Evolution page (was Model Browser).

``ModelBrowserPage`` (class name kept for wizard registration
stability) is Page 7 of the Strength-Model calibration wizard, displayed
as "Model Evolution".  The per-model table moved into the shared
:class:`ModelBrowserWidget`; this page now hosts the
checkpoint-progression view, scoped to whichever model the browser
widget has selected (ensemble) or the lone TrainingResult (single).

Tests focus on:
- Construction: title says "Model Evolution"; widget slots None until setup.
- Browser visibility toggle (ensemble vs single-seed).
- ``_resolve_active_seed``: ensemble + Ensemble row → median seed;
  ensemble + per-seed row → that seed; single-seed → the lone result.
- ``_on_model_selected`` clears plots + JC labels.
- ``_populate_test_combo`` preserves selection across refresh.
- ``_format_model_params``: model-agnostic one-liner (resolved param
  names, ``:.4g``) + "(unavailable)" fallback.
- ``_find_test``: dataset-absent → None; matching id; missing id → None.
- ``_on_compute_predictions`` early-return guards.
- ``validatePage`` always True; ``_clear_display`` resets widget,
  combo, plots, param labels.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtWidgets import QComboBox, QLabel

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.model_browser_page import (
    CHECKPOINT_STAGES,
    ModelBrowserPage,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
    SELECTED_MODEL_ENSEMBLE,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def fresh_state():
    return CalibrationState()


@pytest.fixture
def page(qtbot, fresh_state, ontology_manager):
    p = ModelBrowserPage(state=fresh_state, ontology_manager=ontology_manager)
    qtbot.addWidget(p)
    return p


def _seed_namespace(idx: int, *, ccc: float = 0.9, output_dir: Path | None = None):
    return SimpleNamespace(
        seed_index=idx,
        label=f"seed_{idx:02d}",
        output_dir=str(output_dir) if output_dir is not None else f"/tmp/seed_{idx:02d}",
        training_result=SimpleNamespace(jc_params={
            "A": 200.0 + idx, "B": 100.0, "n": 0.3, "C": 0.01, "m": 0.9,
        }),
        assessment={"summary": {
            "RMSE_median": 10.0, "CCC_median": ccc,
            "adequacy_ratio_median": 0.4,
        }, "per_test": [], "per_test_arrays": {}},
    )


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_title_says_model_evolution(self, page):
        assert page.title() == "Model Evolution"

    def test_subtitle_non_empty(self, page):
        assert page.subTitle().strip() != ""

    def test_pre_setup_slots_none(self, page):
        assert page._test_combo is None
        assert page._compute_btn is None
        assert page._tab_widget is None
        assert page._browser is None
        assert page._browser_group is None

    def test_dicts_empty(self, page):
        assert page._plots == {}
        assert page._param_labels == {}


# ============================================================================
# Module constants
# ============================================================================

class TestModuleConstants:

    def test_checkpoint_stages_seven_entries_in_order(self):
        # Four curriculum stages then the three *selection* snapshots.
        # best_data / best_phys / best_clean are not curriculum points —
        # they latch wherever their criterion bottomed, which for
        # best_data is routinely mid-Phase-2 (campaign §4.6) — so they
        # trail the progression rather than interleaving with it.
        labels = [lab for lab, _ in CHECKPOINT_STAGES]
        filenames = [fn for _, fn in CHECKPOINT_STAGES]
        assert len(CHECKPOINT_STAGES) == 7
        assert filenames == [
            "checkpoint_phase1_end.pt",
            "checkpoint_phase2_mid.pt",
            "checkpoint_phase3_start.pt",
            "checkpoint_final.pt",
            "checkpoint_best_data.pt",
            "checkpoint_best_phys.pt",
            "checkpoint_best_clean.pt",
        ]
        assert "Phase 1" in labels[0]
        assert "Final" in labels[3]
        assert "Best data" in labels[4]
        assert "Best physics" in labels[5]
        assert "Best clean" in labels[6]


# ============================================================================
# _resolve_active_seed
# ============================================================================

class TestResolveActiveSeed:

    def test_none_when_no_training_result(self, page):
        page.state.training_result = None
        assert page._resolve_active_seed() is None

    def test_single_seed_collapses_to_lone_result(self, page):
        page.state.training_result = SimpleNamespace(jc_params={
            "A": 200.0, "B": 100.0, "n": 0.3, "C": 0.01, "m": 0.9,
        })
        page.state.output_dir = Path("/tmp/single")
        active = page._resolve_active_seed()
        assert active is not None
        assert active["label"] == "single_run"
        assert active["seed_index"] == 0

    def test_ensemble_row_selection_uses_median_seed(self, page):
        seed_results = [_seed_namespace(i) for i in range(5)]
        page.state.training_result = SimpleNamespace(
            seed_results=seed_results,
            consensus_params={"A": 202.0, "B": 100.0, "n": 0.3, "C": 0.01, "m": 0.9},
            median_seed_index=2,
        )
        page.state.selected_model_id = SELECTED_MODEL_ENSEMBLE
        active = page._resolve_active_seed()
        assert active is not None
        assert active["seed_index"] == 2
        assert active["label"] == "seed_02"

    def test_per_seed_row_selection_picks_that_seed(self, page):
        seed_results = [_seed_namespace(i) for i in range(5)]
        page.state.training_result = SimpleNamespace(
            seed_results=seed_results,
            consensus_params={},
            median_seed_index=0,
        )
        page.state.selected_model_id = 3
        active = page._resolve_active_seed()
        assert active is not None
        assert active["seed_index"] == 3
        assert active["label"] == "seed_03"

    def test_out_of_range_selection_falls_back_to_median_seed(self, page):
        seed_results = [_seed_namespace(i) for i in range(3)]
        page.state.training_result = SimpleNamespace(
            seed_results=seed_results,
            consensus_params={},
            median_seed_index=1,
        )
        page.state.selected_model_id = 99  # out of range
        active = page._resolve_active_seed()
        assert active is not None
        assert active["seed_index"] == 1

    def test_none_selected_model_id_uses_median_seed(self, page):
        seed_results = [_seed_namespace(i) for i in range(3)]
        page.state.training_result = SimpleNamespace(
            seed_results=seed_results,
            consensus_params={},
            median_seed_index=2,
        )
        page.state.selected_model_id = None
        active = page._resolve_active_seed()
        assert active is not None
        assert active["seed_index"] == 2


# ============================================================================
# _on_model_selected — resets plots + JC labels
# ============================================================================

class TestOnModelSelected:

    def test_clears_all_plots_and_labels(self, page):
        page._plots = {
            "checkpoint_final.pt": MagicMock(),
            "checkpoint_phase1_end.pt": MagicMock(),
        }
        page._param_labels = {
            "checkpoint_final.pt": QLabel("A=350"),
            "checkpoint_phase1_end.pt": QLabel("A=200"),
        }
        page.state.training_result = SimpleNamespace(jc_params={})
        page._on_model_selected(0)
        for plot in page._plots.values():
            plot.clear.assert_called_once()
            plot.refresh.assert_called_once()
        for label in page._param_labels.values():
            assert label.text() == "—"


# ============================================================================
# _populate_test_combo
# ============================================================================

class TestPopulateTestCombo:

    def test_no_dataset_returns_early(self, page, fresh_state):
        # Combo exists but state.dataset is None — should not crash.
        page._test_combo = QComboBox()
        page._populate_test_combo()
        assert page._test_combo.count() == 0

    def test_populates_from_dataset_tests(self, page, fresh_state):
        page._test_combo = QComboBox()
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
            SimpleNamespace(test_id="T2"),
        ])
        page._populate_test_combo()
        assert page._test_combo.count() == 2
        assert page._test_combo.itemText(0) == "T1"
        assert page._test_combo.itemText(1) == "T2"

    def test_preserves_previous_selection(self, page, fresh_state):
        page._test_combo = QComboBox()
        page._test_combo.addItem("T2")
        page._test_combo.setCurrentIndex(0)
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
            SimpleNamespace(test_id="T2"),
        ])
        page._populate_test_combo()
        assert page._test_combo.currentText() == "T2"


# ============================================================================
# _format_jc_params
# ============================================================================

class TestFormatModelParams:

    def test_full_params_one_liner(self, page):
        out = page._format_model_params(
            {"A": 350.5, "B": 100.2, "n": 0.300, "C": 0.0140, "m": 0.900},
        )
        # Model-agnostic: one name=value token per resolved param name
        # (JC default A/B/n/C/m here), compact :.4g formatting.
        assert "A=350.5" in out
        assert "B=100.2" in out
        assert "n=0.3" in out
        assert "C=0.014" in out
        assert "m=0.9" in out

    def test_missing_key_returns_unavailable(self, page):
        assert page._format_model_params({"A": 1.0}) == "(unavailable)"

    def test_non_dict_returns_unavailable(self, page):
        assert page._format_model_params(None) == "(unavailable)"


# ============================================================================
# _find_test
# ============================================================================

class TestFindTest:

    def test_no_dataset_returns_none(self, page, fresh_state):
        fresh_state.dataset = None
        assert page._find_test("T1") is None

    def test_matching_id_returned(self, page, fresh_state):
        t1 = SimpleNamespace(test_id="T1")
        fresh_state.dataset = SimpleNamespace(tests=[t1])
        assert page._find_test("T1") is t1

    def test_missing_id_returns_none(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(test_id="T1"),
        ])
        assert page._find_test("T2") is None


# ============================================================================
# _window_arrays — the loading-window restriction
# ============================================================================

class TestWindowArrays:
    """The page must never hand the network out-of-window points.

    The network's input box is scaled over ``w_point > 0`` only
    (``PINNTrainer._set_normalization``), and since 2026-08-06 its rate
    axis starts at the campaign's sustained-rate envelope rather than
    the 1 /s clamp.  An SHPB unloading tail ramps the rate one to three
    decades below that floor, which put the ``f_rate`` branch several
    axis-widths outside ``[0, 1]``.  Measured on the SS316 campaign
    (box ``[964.7, 4743.5]`` /s, run ``JCPINN_SS316_003``): the branch
    folds non-monotonically below the floor and σ_NN reads 1542 MPa
    against σ_JC 480 MPa at ε = 0.2, 1 /s.
    """

    @staticmethod
    def _test_with_window(mask):
        n = len(mask)
        return SimpleNamespace(
            test_id="T1",
            strain=np.arange(n, dtype=float),
            strain_rate=np.arange(n, dtype=float) * 10.0,
            T_star=np.arange(n, dtype=float) * 0.01,
            stress=np.arange(n, dtype=float) * 100.0,
            w_point=np.asarray(mask),
        )

    def test_only_in_window_points_survive(self, page):
        test = self._test_with_window([0, 0, 1, 1, 1, 0])
        eps, edot, tstar, obs = page._window_arrays(test)
        assert eps.tolist() == [2.0, 3.0, 4.0]
        assert edot.tolist() == [20.0, 30.0, 40.0]
        assert tstar.tolist() == [0.02, 0.03, 0.04]
        assert obs.tolist() == [200.0, 300.0, 400.0]

    def test_all_four_arrays_stay_parallel(self, page):
        test = self._test_with_window([0, 1, 0, 1, 1, 0, 0])
        arrays = page._window_arrays(test)
        assert len({a.shape for a in arrays}) == 1

    def test_absent_mask_falls_back_to_full_trace(self, page):
        """A dataset that never carried w_point still renders."""
        test = SimpleNamespace(
            test_id="T1",
            strain=np.arange(4, dtype=float),
            strain_rate=np.arange(4, dtype=float),
            T_star=np.arange(4, dtype=float),
            stress=np.arange(4, dtype=float),
        )
        eps, _, _, _ = page._window_arrays(test)
        assert eps.tolist() == [0.0, 1.0, 2.0, 3.0]

    def test_all_zero_mask_falls_back_to_full_trace(self, page):
        """An empty window is a degenerate test, not an empty plot.

        Returning nothing here would leave the caller with a blank
        canvas and no explanation; the full trace is wrong-domain but
        at least visible, and it is what the page rendered before the
        mask was applied.
        """
        test = self._test_with_window([0, 0, 0, 0])
        eps, _, _, _ = page._window_arrays(test)
        assert eps.size == 4


# ============================================================================
# _on_compute_predictions — early-return guards
# ============================================================================

class TestOnComputePredictionsGuards:

    def test_no_training_result_warns(self, page, fresh_state):
        page.state.training_result = None
        with pytest.MonkeyPatch.context() as m:
            warn = MagicMock()
            m.setattr(page, "show_warning", warn)
            page._on_compute_predictions()
        assert warn.called
        assert "No Results" in warn.call_args[0][0]

    def test_no_dataset_warns(self, page, fresh_state):
        page.state.training_result = SimpleNamespace(jc_params={})
        page.state.dataset = None
        with pytest.MonkeyPatch.context() as m:
            warn = MagicMock()
            m.setattr(page, "show_warning", warn)
            page._on_compute_predictions()
        assert warn.called
        assert "No Dataset" in warn.call_args[0][0]


# ============================================================================
# validatePage / _clear_display
# ============================================================================

class TestValidatePage:

    def test_returns_true_unconditionally(self, page):
        assert page.validatePage() is True


class TestClearDisplay:

    def test_resets_combo_plots_labels(self, page):
        page._test_combo = QComboBox()
        page._test_combo.addItem("T1")
        page._plots = {"f.pt": MagicMock()}
        page._param_labels = {"f.pt": QLabel("A=200")}
        page._clear_display()
        assert page._test_combo.count() == 0
        page._plots["f.pt"].clear.assert_called_once()
        assert page._param_labels["f.pt"].text() == "—"

    def test_defensive_against_missing_widgets(self, page):
        # Pre-setup: every slot is None — _clear_display must not raise.
        page._test_combo = None
        page._plots = {}
        page._param_labels = {}
        page._browser = None
        page._clear_display()  # no exception
