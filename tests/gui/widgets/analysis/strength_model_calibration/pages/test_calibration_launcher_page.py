"""Unit tests for CalibrationLauncherPage (Page 0).

The launcher hosts a material combo, the
:class:`CalibrationBrowsePanel` widget, and four workflow buttons.
Tests cover construction, the panel wiring, the action-button enable
state (gated on selection), and the material-combo population path.
Action bodies themselves are skeleton in Wave 3.2; full New/Load
wiring lands in Wave 3.3 and is tested there.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.pages.calibration_launcher_page import (
    CalibrationLauncherPage,
    _empty_query_fn,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
    CalibrationRunSummary,
)


@pytest.fixture
def state():
    return CalibrationState()


@pytest.fixture
def stub_om():
    om = MagicMock()
    om.domain_queries.get_instances_of_class.return_value = [
        {"uri": "dyn:A356", "name": "A356", "label": "Al A356"},
        {"uri": "dyn:Cu101", "name": "Cu101", "label": "Cu 101"},
    ]
    return om


@pytest.fixture
def page(qtbot, state, stub_om):
    p = CalibrationLauncherPage(state, stub_om)
    qtbot.addWidget(p)
    return p


def _make_summary(run_name="run1") -> CalibrationRunSummary:
    return CalibrationRunSummary(
        run_dir=Path(f"/tmp/{run_name}"),
        run_name=run_name,
        method="JCPINN",
        is_ensemble=False,
        n_seeds=1,
        jc_params={"A": 350.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
        mean_ccc=0.95,
        n_tests=13,
        is_active=True,
        timestamp="2026-05-22T10:00:00",
        card_uri=f"dyn:{run_name}_card",
        activity_uri=f"dyn:{run_name}_activity",
    )


class TestConstruction:

    def test_title_set(self, page):
        assert page.title() == "Model Browser"

    def test_browse_panel_attached(self, page):
        # _setup_ui is called from initializePage; force it via show().
        page._setup_ui()
        assert page._browse_panel is not None

    def test_four_action_buttons_exposed(self, page):
        page._setup_ui()
        for attr in ("_btn_new", "_btn_load", "_btn_fork", "_btn_continue"):
            assert getattr(page, attr) is not None

    def test_query_fn_defaults_to_empty_stub(self, qtbot, state, stub_om):
        p = CalibrationLauncherPage(state, stub_om)
        qtbot.addWidget(p)
        assert p._query_fn is _empty_query_fn

    def test_query_fn_override_persists(self, qtbot, state, stub_om):
        custom_fn = lambda uri: [_make_summary()]
        p = CalibrationLauncherPage(state, stub_om, query_fn=custom_fn)
        qtbot.addWidget(p)
        assert p._query_fn is custom_fn


class TestActionButtonEnableState:

    def test_no_selection_only_new_enabled(self, page):
        page._setup_ui()
        assert page._btn_new.isEnabled()
        assert not page._btn_load.isEnabled()
        assert not page._btn_fork.isEnabled()
        assert not page._btn_continue.isEnabled()

    def test_selection_enables_load_fork_continue(self, page):
        page._setup_ui()
        page._on_run_selected(_make_summary())
        assert page._btn_load.isEnabled()
        assert page._btn_fork.isEnabled()
        assert page._btn_continue.isEnabled()
        assert page._btn_new.isEnabled()

    def test_material_change_clears_selection(self, page):
        page._setup_ui()
        page._on_run_selected(_make_summary())
        assert page._btn_load.isEnabled()
        page._on_material_changed(0)
        assert page._selected_summary is None
        assert not page._btn_load.isEnabled()


class TestMaterialPopulation:

    def test_initialize_page_populates_combo(self, page, stub_om):
        page.initializePage()
        # First entry is the "— Select Material —" sentinel; then the
        # stubbed material instances follow.
        assert page._material_combo.count() == 3  # sentinel + A356 + Cu101
        assert page._material_combo.itemData(1) == "dyn:A356"
        assert page._material_combo.itemData(2) == "dyn:Cu101"

    def test_initialize_page_idempotent_population(self, page, stub_om):
        page.initializePage()
        page.initializePage()
        # get_instances_of_class only called once — second initialize
        # hits the `if not self._materials:` short-circuit.
        assert stub_om.domain_queries.get_instances_of_class.call_count == 1


class TestEmptyQueryFn:

    def test_returns_empty_list_for_any_material(self):
        assert _empty_query_fn("dyn:A356") == []
        assert _empty_query_fn("dyn:Anything") == []


class TestValidatePage:

    def test_always_returns_true(self, page):
        # Launcher never blocks navigation; action buttons drive page
        # advancement explicitly.
        assert page.validatePage() is True


class TestContinueSkeletonBody:

    def test_continue_action_logs_selection(self, page, caplog):
        page._setup_ui()
        page._on_run_selected(_make_summary("conttest"))
        import logging
        with caplog.at_level(logging.INFO):
            page._on_continue_clicked()
        assert any("conttest" in r.message for r in caplog.records)


# ============================================================================
# New + Load action wiring (Wave 3.3)
# ============================================================================

class _StubWizard:
    """Minimal wizard stand-in for action-handler tests.

    Captures the calls into the wizard surface the action handlers
    touch — state assignment, page-state propagation, view-mode
    application, and next() advancement.  No QWizard is needed; the
    launcher only uses the handful of attributes / methods exposed
    here, and exercising it without a real wizard sidesteps
    QWizard's strict page-id lifecycle.
    """

    def __init__(self):
        self.state = None
        self.propagate_calls = 0
        self.view_mode_calls: list[bool] = []
        self.next_calls = 0

    def _propagate_state_to_pages(self):
        self.propagate_calls += 1

    def _apply_view_mode_all_pages(self, view_only):
        self.view_mode_calls.append(view_only)

    def next(self):
        self.next_calls += 1


@pytest.fixture
def page_with_stub_wizard(qtbot, state, stub_om, monkeypatch):
    p = CalibrationLauncherPage(state, stub_om)
    qtbot.addWidget(p)
    p._setup_ui()
    stub = _StubWizard()
    stub.state = state
    monkeypatch.setattr(p, "wizard", lambda: stub)
    return p, stub


class TestNewAction:

    def test_replaces_state_with_fresh_instance(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        original_state = stub.state
        page._on_new_clicked()
        assert isinstance(stub.state, CalibrationState)
        assert stub.state is not original_state

    def test_propagates_state_and_clears_view_mode(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        page._on_new_clicked()
        assert stub.propagate_calls == 1
        assert stub.view_mode_calls == [False]

    def test_navigates_via_wizard_next(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        page._on_new_clicked()
        assert stub.next_calls == 1

    def test_next_target_is_dqv_setup(self, page_with_stub_wizard):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_DQV_SETUP,
        )
        page, _ = page_with_stub_wizard
        page._on_new_clicked()
        assert page._next_target_id == PAGE_DQV_SETUP

    def test_works_without_selection(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        assert page._selected_summary is None
        page._on_new_clicked()
        assert stub.next_calls == 1


class TestLoadAction:

    def test_requires_selection(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        assert page._selected_summary is None
        page._on_load_clicked()
        assert stub.next_calls == 0
        assert stub.propagate_calls == 0

    def test_calls_from_run_folder_with_run_dir(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        summary = _make_summary("loadrun")
        page._on_run_selected(summary)

        called_with: dict = {}

        def fake_from_run_folder(run_dir, om):
            called_with["run_dir"] = run_dir
            called_with["om"] = om
            return CalibrationState()

        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, run_dir, om: fake_from_run_folder(run_dir, om)),
        )
        page._on_load_clicked()
        assert called_with["run_dir"] == summary.run_dir
        assert called_with["om"] is page.ontology_manager

    def test_load_sets_view_mode_true(self, page_with_stub_wizard, monkeypatch):
        page, stub = page_with_stub_wizard
        page._on_run_selected(_make_summary())
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_load_clicked()
        assert stub.view_mode_calls == [True]

    def test_next_target_is_evaluation(self, page_with_stub_wizard, monkeypatch):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_EVALUATION,
        )
        page, _ = page_with_stub_wizard
        page._on_run_selected(_make_summary())
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_load_clicked()
        assert page._next_target_id == PAGE_EVALUATION

    def test_from_run_folder_failure_aborts_navigation(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        page._on_run_selected(_make_summary())

        def boom(cls, *_a, **_kw):
            raise FileNotFoundError("synthetic")

        monkeypatch.setattr(
            CalibrationState, "from_run_folder", classmethod(boom),
        )
        # Suppress the show_error dialog so the test stays headless.
        monkeypatch.setattr(page, "show_error", lambda *a, **kw: None)
        page._on_load_clicked()
        assert stub.next_calls == 0
        assert stub.propagate_calls == 0


class TestNextIdOverride:

    def test_nextid_returns_target(self, page):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_DQV_SETUP, PAGE_EVALUATION,
        )
        page._next_target_id = PAGE_DQV_SETUP
        assert page.nextId() == PAGE_DQV_SETUP
        page._next_target_id = PAGE_EVALUATION
        assert page.nextId() == PAGE_EVALUATION


class TestForkAction:

    def test_requires_selection(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        page._on_fork_clicked()
        assert stub.next_calls == 0

    def test_marks_workflow_mode_fork(self, page_with_stub_wizard, monkeypatch):
        page, stub = page_with_stub_wizard
        summary = _make_summary("parent_run")
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_fork_clicked()
        assert stub.state.workflow_mode == "fork"

    def test_sets_parent_uris_from_summary(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        summary = _make_summary("parent_run")
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_fork_clicked()
        assert stub.state.parent_card_uri == summary.card_uri
        assert stub.state.parent_activity_uri == summary.activity_uri

    def test_clears_parent_training_outputs(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        page._on_run_selected(_make_summary())

        loaded = CalibrationState()
        loaded.training_result = object()
        loaded.assessment = {"summary": {}}
        loaded.uncertainty = {"covariance_matrix": [[1]]}
        loaded.forward_predictions = {1000: object()}

        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: loaded),
        )
        page._on_fork_clicked()
        assert stub.state.training_result is None
        assert stub.state.assessment is None
        assert stub.state.uncertainty is None
        assert stub.state.forward_predictions is None

    def test_fork_navigates_to_dqv_setup_in_edit_mode(
        self, page_with_stub_wizard, monkeypatch,
    ):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_DQV_SETUP,
        )
        page, stub = page_with_stub_wizard
        page._on_run_selected(_make_summary())
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_fork_clicked()
        assert page._next_target_id == PAGE_DQV_SETUP
        assert stub.view_mode_calls == [False]
        assert stub.next_calls == 1

    def test_fork_from_run_folder_failure_aborts(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        page._on_run_selected(_make_summary())
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: (_ for _ in ()).throw(
                FileNotFoundError("synthetic"),
            )),
        )
        monkeypatch.setattr(page, "show_error", lambda *a, **kw: None)
        page._on_fork_clicked()
        assert stub.next_calls == 0
