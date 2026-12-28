"""Tests for ``dynamat.gui.widgets.analysis.strength_model_calibration.pages.forward_predictions_page``.

``ForwardPredictionsPage`` is Page 10 of the Strength-Model calibration
wizard.  Runs the constitutive ODE solver at a fixed set of
synthetic strain rates spanning the dataset rate envelope and
plots three trajectory views (stress-strain, stress vs time,
adiabatic heating).  Cached predictions feed the Export page's
MAT_224 write.

The compute path drives a torch + scipy ODE solve per rate.  Tests
focus on the surrounding dispatch + state-mutation logic (early
returns, network-resolver fallback, clear behaviour) and skip the
end-to-end solve, which is covered by the calibration.pinn.forward.solver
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
- ``_on_compute_predictions`` launch path: the worker is handed
  CPU ``eval()`` *copies* of every sweep network (the originals stay
  on their device, in ``train()``, for the pages that still hold
  them) and ``_forward_network`` follows the representative to its
  copy.  Regression cover for the ensemble refactor's unbound
  ``network``, which aborted the process on every click.
- ``_on_compute_predictions`` failure path: an exception becomes a
  "Forward Sweep Failed" dialog with a traceback, the Compute button
  is re-armed and the progress dialog cleared, rather than PyQt
  killing the wizard.
- The Compute button's own wiring: clicking it (rather than calling
  the slot directly, as every other test here does) reaches the
  page's early return and the launch path.  ``clicked`` emits a
  surplus ``checked: bool`` that PyQt only truncates for slots whose
  code object refuses it, and ``guarded_slot``'s ``*args`` wrapper
  claimed otherwise — so the real button raised ``TypeError`` before
  any tested logic ran and no sweep ever launched.
- ``validatePage`` returns True unconditionally.
- ``_clear_display`` clears every plot, resets every legend's range
  to (0, 0) and restores the rate-range label placeholder — and
  leaves the cached sweep alone.  ``initializePage`` calls it on
  every forward entry, so dropping ``state.forward_predictions``
  there discarded solves nothing had invalidated.
- ``_restore_cached_sweep`` repaints a surviving sweep on page
  entry, keeps ``_predictions`` a mirror of the state cache (an
  absent cache drops a stale page-local copy), and renders the
  monotonicity diagnostics only when ``_forward_network`` survived
  with it.
- ``_sync_checkpoint_combo`` seeds the checkpoint selector from the
  stage the run already names — ``dyn:hasForwardCheckpoint`` first,
  else ``dyn:hasExportSnapshot`` — instead of the historical
  hardcoded ``best_data``, without clearing a cached sweep and
  without raising before the UI is built.  The old default disagreed
  with the Export page's (``final``), so every run tripped the
  "Snapshot / Surrogate Split" confirm on export.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel

from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
    DYN_NS,
)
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
        for attr in [
            "_target_strain_input", "_rate_step_input", "_T0_input",
            "_n_eval_input", "_rate_range_label", "_compute_btn",
        ]:
            assert getattr(page, attr) is None, f"{attr} not None"

    def test_plot_legend_predictions_dicts_empty(self, page):
        assert page._plots == {}
        assert page._legends == {}
        assert page._predictions == {}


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
        """Ensemble + default (Ensemble row) selection → median seed network."""
        net = object()
        median_tr = SimpleNamespace(network=net)
        median_sr = SimpleNamespace(training_result=median_tr)
        other_sr = SimpleNamespace(training_result=SimpleNamespace(network=object()))
        fresh_state.training_result = SimpleNamespace(
            consensus_params={"A": 200.0},  # marks is_ensemble True
            median_seed_index=1,
            seed_results=[other_sr, median_sr, other_sr],
        )
        assert page._resolve_network() is net

    def test_ensemble_seed_without_training_result_returns_none(
        self, page, fresh_state,
    ):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
            median_seed_index=0,
            seed_results=[SimpleNamespace()],  # no .training_result
        )
        assert page._resolve_network() is None

    def test_ensemble_index_out_of_range_returns_none(self, page, fresh_state):
        fresh_state.training_result = SimpleNamespace(
            consensus_params={},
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
# _on_compute_predictions — worker launch
# ============================================================================

#: The ranges every dataset carries (the card is written with them), SS316's.
_RANGES = {"strain_range": (0.002, 0.41), "strain_rate_range": (218.3, 4743.5),
           "T_star_range": (6.4e-05, 0.08), "melting_point": 1648.0}


class TestGridRangeNotes:
    """The sweep's end rates and T0 against the card's ranges (2026-12-27)."""

    @pytest.fixture
    def notes(self, page, fresh_state):
        fresh_state.dataset = SimpleNamespace(**_RANGES)
        return page._grid_range_notes

    def test_the_campaigns_grid_is_quiet(self, notes):
        assert notes([500, 1000, 1500, 2000, 2500, 3000, 3500], 293.0) == []

    def test_an_end_rate_past_the_card_says_so(self, notes):
        assert notes([500, 8000], 293.0) == [
            "The strain rate 8000 /s is above the card's range of 218.3-4744 /s."]

    def test_a_cold_start_says_so(self, notes):
        (note,) = notes([1000], 77.0)
        assert note.startswith("T* -0.1594 is below the card's range")
        assert note.endswith("(T0 = 77 K)")

    def test_the_notes_show_with_the_result(self, page, fresh_state):
        page.initializePage()
        fresh_state.dataset = SimpleNamespace(**_RANGES)
        page._forward_per_test_rates = np.array([900.0, 1100.0])
        page._forward_rates = [500, 8000]
        page._forward_range_notes = page._grid_range_notes([500, 8000], 293.0)
        page._render_plots = page._render_diagnostics = lambda: None
        page._on_forward_finished({500: object(), 8000: object()})
        assert ("Outside the card's ranges: The strain rate 8000 /s is above"
                in page._rate_range_label.text())


class TestOnComputePredictionsLaunch:
    """The path past the early returns, down to ``worker.start()``.

    Regression cover for the ensemble refactor, which renamed the
    resolver's result to ``networks`` but left the CPU-move block
    reading a now-unbound ``network`` — every Compute click raised
    ``UnboundLocalError`` out of the Qt slot and aborted the process.
    The early-return tests above all stop short of that line, so
    nothing caught it.
    """

    def test_launch_hands_worker_cpu_eval_copies(
        self, page, fresh_state, monkeypatch,
    ):
        torch = pytest.importorskip("torch")
        from dynamat.models.calibration.pinn.forward import checkpoint
        from dynamat.gui.widgets.analysis.strength_model_calibration.workers \
            import forward_predictions_worker as worker_mod

        page.initializePage()  # builds the parameter spin boxes

        # Two networks left in train() mode, as training leaves them.
        net_a, net_b = torch.nn.Linear(2, 1), torch.nn.Linear(2, 1)
        net_a.train()
        net_b.train()
        fresh_state.training_result = SimpleNamespace(network=net_a)
        # net_b is the representative — the sweep must re-point it at
        # net_b's *copy*, not hand the diagnostics the original.
        monkeypatch.setattr(
            page, "_resolve_sweep_networks", lambda: ([net_a, net_b], net_b),
        )

        fresh_state.dataset = SimpleNamespace(tests=[
            SimpleNamespace(
                strain_rate=np.array([900.0, 1100.0]),
                w_point=np.array([1.0, 1.0]),
            ),
        ], **_RANGES)
        monkeypatch.setattr(
            checkpoint, "material_from_dataset", lambda ds: SimpleNamespace(),
        )

        fake_worker_cls = MagicMock()
        monkeypatch.setattr(
            worker_mod, "ForwardPredictionsWorker", fake_worker_cls,
        )

        try:
            page._on_compute_predictions()

            fake_worker_cls.assert_called_once()
            kwargs = fake_worker_cls.call_args.kwargs
            handed = kwargs["network"]

            assert len(handed) == 2
            # Copies, not the shared modules other pages still hold.
            assert handed[0] is not net_a and handed[1] is not net_b
            for net in handed:
                assert next(net.parameters()).device.type == "cpu"
                assert not net.training, "sweep networks must be in eval()"
            assert kwargs["device"] == "cpu"
            # Diagnostics representative follows net_b by position.
            assert page._forward_network is handed[1]
            # Originals untouched.
            assert net_a.training and net_b.training
            fake_worker_cls.return_value.start.assert_called_once()
        finally:
            dlg = getattr(page, "_forward_progress_dialog", None)
            if dlg is not None:
                dlg.close()

    def test_launch_failure_reports_instead_of_aborting(
        self, page, fresh_state, monkeypatch,
    ):
        """``guarded_slot`` turns a fatal slot exception into a dialog.

        PyQt routes an unhandled slot exception to ``qFatal``; the
        wizard — and any unexported calibration run in its state —
        dies with it.  The guard must contain the failure, re-arm the
        Compute button, and leave no orphaned modal dialog behind.
        """
        page.initializePage()
        page._compute_btn.setEnabled(False)  # as the launch path leaves it
        page._forward_progress_dialog = MagicMock()  # orphaned modal

        boom = RuntimeError("resolver exploded")
        monkeypatch.setattr(
            page, "_resolve_sweep_networks",
            MagicMock(side_effect=boom),
        )
        fresh_state.training_result = SimpleNamespace(network=object())
        fresh_state.dataset = SimpleNamespace(tests=[SimpleNamespace()])

        errors: list = []
        monkeypatch.setattr(
            page, "show_error",
            lambda title, msg, details=None: errors.append((title, msg, details)),
        )

        page._on_compute_predictions()  # must not raise

        assert len(errors) == 1
        assert errors[0][0] == "Forward Sweep Failed"
        assert "resolver exploded" in errors[0][1]
        assert "Traceback" in errors[0][2]
        # Cleanup re-armed the page rather than leaving it wedged.
        assert page._compute_btn.isEnabled()
        assert page._forward_progress_dialog is None
        assert page._forward_worker is None


# ============================================================================
# Compute button wiring
# ============================================================================

class TestComputeButtonWiring:
    """Reach the slot the way the user does — through the button.

    Every other test in this file calls ``_on_compute_predictions()``
    directly, which is how the wiring shipped broken: ``clicked``
    emits ``checked: bool``, and PyQt only truncates that surplus
    argument for slots whose code object says they cannot take it.
    ``guarded_slot``'s ``*args`` wrapper said the opposite, so the
    real button raised ``TypeError`` before any of the tested logic
    ran, no sweep ever launched, and ``mat224/`` was never written.
    """

    def test_clicking_compute_reaches_the_slot(
        self, qtbot, page, fresh_state, monkeypatch,
    ):
        page.initializePage()
        warnings: list = []
        errors: list = []
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: warnings.append((title, msg)),
        )
        monkeypatch.setattr(
            page, "show_error",
            lambda title, msg, details=None: errors.append((title, msg)),
        )

        # Empty state, so the slot takes its first early return.  What
        # matters is *which* message comes back: the page's own "No
        # Results", not a TypeError from the signal hand-off.
        qtbot.mouseClick(page._compute_btn, Qt.MouseButton.LeftButton)

        assert errors == [], f"click raised inside the guard: {errors}"
        assert [t for t, _ in warnings] == ["No Results"]

    def test_clicking_compute_launches_the_sweep(
        self, qtbot, page, fresh_state, monkeypatch,
    ):
        """Through the button, all the way to ``worker.start()``."""
        page.initializePage()
        errors: list = []
        monkeypatch.setattr(
            page, "show_error",
            lambda title, msg, details=None: errors.append((title, msg)),
        )
        monkeypatch.setattr(
            page, "show_warning",
            lambda title, msg: errors.append((title, msg)),
        )

        net = MagicMock()
        monkeypatch.setattr(
            page, "_resolve_sweep_networks", lambda: ([net], net),
        )
        test = SimpleNamespace(
            strain_rate=np.array([900.0, 1100.0]),
            w_point=np.array([1.0, 1.0]),
        )
        fresh_state.training_result = SimpleNamespace(network=net)
        fresh_state.dataset = SimpleNamespace(tests=[test], **_RANGES)

        fake_worker_cls = MagicMock()
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration"
            ".workers.forward_predictions_worker.ForwardPredictionsWorker",
            fake_worker_cls,
        )
        monkeypatch.setattr(
            "dynamat.models.calibration.pinn.forward.checkpoint"
            ".material_from_dataset",
            lambda ds: SimpleNamespace(),
        )

        try:
            qtbot.mouseClick(page._compute_btn, Qt.MouseButton.LeftButton)

            assert errors == [], f"click did not reach the launch: {errors}"
            fake_worker_cls.return_value.start.assert_called_once()
        finally:
            dlg = getattr(page, "_forward_progress_dialog", None)
            if dlg is not None:
                dlg.close()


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
    """Display-only: the hook blanks widgets, it does not drop the sweep.

    ``initializePage`` calls ``_clear_display`` on every forward entry
    to the page, so clearing ``state.forward_predictions`` here threw
    away a solve nothing had invalidated whenever the user navigated
    Back past Page 10 and forward again — while leaving
    ``dyn:hasForwardCheckpoint`` pinned, which is the state the Export
    page's "Forward Predictions Not Computed" confirm exists to catch.
    The cache's real owners (the two combo invalidators,
    ``reset_from_training``, the launcher, the wizard restart) all
    still clear it.
    """

    def test_resets_plots_legends_and_label(self, page, fresh_state):
        page._plots = {"a": MagicMock(), "b": MagicMock()}
        page._legends = {"a": MagicMock(), "b": MagicMock()}
        page._rate_range_label = QLabel("stale")

        page._clear_display()

        page._plots["a"].clear.assert_called_once()
        page._plots["b"].clear.assert_called_once()
        page._legends["a"].set_range.assert_called_once_with(0.0, 0.0)
        page._legends["b"].set_range.assert_called_once_with(0.0, 0.0)
        assert "Compute Predictions" in page._rate_range_label.text()

    def test_leaves_the_cached_sweep_alone(self, page, fresh_state):
        page._plots = {}
        page._legends = {}
        page._rate_range_label = QLabel("stale")
        page._predictions = {500: "pred"}
        fresh_state.forward_predictions = {500: "pred"}

        page._clear_display()

        assert page._predictions == {500: "pred"}
        assert fresh_state.forward_predictions == {500: "pred"}

    def test_defensive_against_missing_widgets(self, page):
        page._plots = {}
        page._legends = {}
        page._rate_range_label = None
        page._clear_display()  # must not raise


# ============================================================================
# _sync_checkpoint_combo
# ============================================================================

class TestSyncCheckpointCombo:
    """The combo follows the stage the run already names.

    Before this, the combo opened on ``best_data`` unconditionally
    while the Export page derives its cards from
    ``dyn:hasExportSnapshot`` (default ``final``).  Every run that
    computed a sweep without touching the combo therefore tripped the
    Export page's "Snapshot / Surrogate Split" confirm, and because the
    combo never restored a pinned tag either, the recompute meant to
    align the two silently re-pinned ``best_data`` and the split came
    back.
    """

    FORWARD = f"{DYN_NS}hasForwardCheckpoint"
    SNAPSHOT = f"{DYN_NS}hasExportSnapshot"

    def test_follows_export_snapshot_when_no_sweep_pinned(
        self, page, fresh_state,
    ):
        fresh_state.calibration_config_form_data = {
            self.SNAPSHOT: "best_clean",
        }
        page.initializePage()
        assert page._selected_checkpoint_name() == "checkpoint_best_clean.pt"

    def test_pinned_forward_checkpoint_wins_over_export_snapshot(
        self, page, fresh_state,
    ):
        fresh_state.calibration_config_form_data = {
            self.FORWARD: "phase3_start",
            self.SNAPSHOT: "best_clean",
        }
        page.initializePage()
        assert page._selected_checkpoint_name() == "checkpoint_phase3_start.pt"

    def test_unpinned_run_keeps_the_first_choice(self, page, fresh_state):
        fresh_state.calibration_config_form_data = {}
        page.initializePage()
        assert page._selected_checkpoint_name() == "checkpoint_best_data.pt"

    def test_unknown_tag_leaves_the_selection_alone(self, page, fresh_state):
        fresh_state.calibration_config_form_data = {self.FORWARD: "epoch_42"}
        page.initializePage()
        assert page._selected_checkpoint_name() == "checkpoint_best_data.pt"

    def test_restoring_the_pin_does_not_clear_a_cached_sweep(
        self, page, fresh_state,
    ):
        """Moving the widget onto the run's own pin is not a user change.

        ``_on_checkpoint_changed`` clears ``forward_predictions``; the
        sync must not fire it, or restoring a pin would discard the
        very sweep that wrote it.
        """
        page.initializePage()  # builds the combo (opens on best_data)
        fresh_state.calibration_config_form_data = {self.FORWARD: "final"}
        fresh_state.forward_predictions = {1000: "pred"}

        page._sync_checkpoint_combo()

        assert page._selected_checkpoint_name() == "checkpoint_final.pt"
        assert fresh_state.forward_predictions == {1000: "pred"}

    def test_noop_before_the_ui_is_built(self, page, fresh_state):
        fresh_state.calibration_config_form_data = {self.FORWARD: "final"}
        assert page._checkpoint_combo is None
        page._sync_checkpoint_combo()  # must not raise


# ============================================================================
# _restore_cached_sweep
# ============================================================================

class TestRestoreCachedSweep:
    """A solve survives leaving the page; page entry repaints it.

    Regression cover for the entry-clears-the-cache defect: the ODE
    sweep is ~7 integrations, and Back-then-forward past Page 10 used
    to discard it silently while ``dyn:hasForwardCheckpoint`` stayed
    pinned — the exact contradiction the Export page's "Forward
    Predictions Not Computed" confirm reports.
    """

    def test_page_entry_repaints_a_surviving_sweep(
        self, page, fresh_state, monkeypatch,
    ):
        page.initializePage()  # first entry: builds the UI, nothing cached
        fresh_state.forward_predictions = {1000: "pred", 2000: "pred"}
        rendered = []
        monkeypatch.setattr(page, "_render_plots", lambda: rendered.append(1))

        page.initializePage()  # Back, then forward again

        assert fresh_state.forward_predictions == {1000: "pred", 2000: "pred"}
        assert page._predictions == {1000: "pred", 2000: "pred"}
        assert rendered == [1]
        assert "1000" in page._rate_range_label.text()

    def test_no_cache_leaves_the_empty_state(self, page, fresh_state):
        page.initializePage()
        assert page._predictions == {}
        assert "Compute Predictions" in page._rate_range_label.text()

    def test_absent_cache_drops_a_stale_page_local_copy(
        self, page, fresh_state,
    ):
        """``_predictions`` mirrors state — it must not outlive it."""
        page.initializePage()
        page._predictions = {500: "stale"}
        page._forward_network = "NET"
        fresh_state.forward_predictions = None

        page._restore_cached_sweep()

        assert page._predictions == {}
        assert page._forward_network is None

    def test_diagnostics_wait_for_the_sweep_network(
        self, page, fresh_state, monkeypatch,
    ):
        """A rebuilt page has no ``_forward_network`` to diagnose against."""
        page.initializePage()
        fresh_state.forward_predictions = {1000: "pred"}
        page._forward_network = None
        monkeypatch.setattr(page, "_render_plots", lambda: None)
        diagnosed = []
        monkeypatch.setattr(
            page, "_render_diagnostics", lambda: diagnosed.append(1),
        )
        cleared = []
        monkeypatch.setattr(
            page, "_clear_diagnostics", lambda msg: cleared.append(msg),
        )

        page._restore_cached_sweep()

        assert diagnosed == []
        assert cleared and "Compute Predictions" in cleared[0]

    def test_diagnostics_render_when_the_network_survived(
        self, page, fresh_state, monkeypatch,
    ):
        page.initializePage()
        fresh_state.forward_predictions = {1000: "pred"}
        page._forward_network = "NET"
        monkeypatch.setattr(page, "_render_plots", lambda: None)
        diagnosed = []
        monkeypatch.setattr(
            page, "_render_diagnostics", lambda: diagnosed.append(1),
        )

        page._restore_cached_sweep()

        assert diagnosed == [1]
