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
        method="PINN",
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


class TestRefreshRuns:
    """refresh_runs() — the session-staleness fix (2026-08-03).

    The browse panel only re-walked the disk on material-combo
    *changes*, so a run exported in-session never appeared after the
    post-export ``wizard.restart()`` (combo selection retained → no
    ``currentIndexChanged``) until the app was restarted.  The wizard
    now calls ``refresh_runs()`` from its ``currentIdChanged`` hook;
    these tests pin the method's contract.
    """

    def _page_with_query(self, qtbot, state, stub_om):
        calls: list[str] = []

        def query_fn(uri):
            calls.append(uri)
            return [_make_summary()]

        p = CalibrationLauncherPage(state, stub_om, query_fn=query_fn)
        qtbot.addWidget(p)
        p.initializePage()
        return p, calls

    def test_refresh_requeries_current_material(self, qtbot, state, stub_om):
        p, calls = self._page_with_query(qtbot, state, stub_om)
        p._material_combo.setCurrentIndex(1)  # A356 → first query
        assert calls == ["dyn:A356"]
        p.refresh_runs()
        # Same material re-queried without a combo change — the exact
        # path that was dead before the fix.
        assert calls == ["dyn:A356", "dyn:A356"]

    def test_refresh_replaces_stale_selection(self, qtbot, state, stub_om):
        """The pre-refresh summary object never survives a refresh.

        ``set_material`` auto-selects row 0 of the fresh cohort, so the
        post-refresh selection is a *newly queried* summary — the stale
        object (potentially pointing at a deleted or superseded run
        folder) is replaced, not retained.
        """
        p, _calls = self._page_with_query(qtbot, state, stub_om)
        p._material_combo.setCurrentIndex(1)
        stale = _make_summary("stale_run")
        p._on_run_selected(stale)
        assert p._btn_load.isEnabled()
        p.refresh_runs()
        assert p._selected_summary is not stale
        assert p._selected_summary.run_name == "run1"  # fresh row 0
        assert p._btn_load.isEnabled()

    def test_refresh_noop_without_material(self, qtbot, state, stub_om):
        p, calls = self._page_with_query(qtbot, state, stub_om)
        # Combo sits on the "— Select Material —" sentinel (data None).
        p.refresh_runs()
        assert calls == []

    def test_refresh_noop_before_setup_ui(self, qtbot, state, stub_om):
        # The wizard's currentIdChanged hook can fire before the lazy
        # _setup_ui has built the widgets — must not crash.
        p = CalibrationLauncherPage(state, stub_om)
        qtbot.addWidget(p)
        p.refresh_runs()
        assert p._selected_summary is None


class TestEmptyQueryFn:

    def test_returns_empty_list_for_any_material(self):
        assert _empty_query_fn("dyn:A356") == []
        assert _empty_query_fn("dyn:Anything") == []


class TestValidatePage:

    def test_always_returns_true(self, page):
        # Launcher never blocks navigation; action buttons drive page
        # advancement explicitly.
        assert page.validatePage() is True


class TestContinueAction:

    def test_requires_selection(self, page_with_stub_wizard):
        page, stub = page_with_stub_wizard
        page._on_continue_clicked()
        assert stub.next_calls == 0

    def test_missing_checkpoint_aborts(
        self, page_with_stub_wizard, monkeypatch, tmp_path,
    ):
        page, stub = page_with_stub_wizard
        summary = CalibrationRunSummary(
            run_dir=tmp_path,  # no checkpoint_final.pt
            run_name="missing_ckpt", method="PINN", is_ensemble=False,
            n_seeds=1, jc_params={"A": 350.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            mean_ccc=0.9, n_tests=10, is_active=True,
            timestamp="2026-05-22T10:00:00",
            card_uri="dyn:missing_ckpt_card",
            activity_uri="dyn:missing_ckpt_activity",
        )
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        monkeypatch.setattr(page, "show_error", lambda *a, **kw: None)
        page._on_continue_clicked()
        assert stub.next_calls == 0

    def test_continue_sets_workflow_and_checkpoint(
        self, page_with_stub_wizard, monkeypatch, tmp_path,
    ):
        page, stub = page_with_stub_wizard
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        summary = CalibrationRunSummary(
            run_dir=tmp_path, run_name="cont1", method="PINN",
            is_ensemble=False, n_seeds=1,
            jc_params={"A": 350.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            mean_ccc=0.9, n_tests=10, is_active=True,
            timestamp="2026-05-22T10:00:00",
            card_uri="dyn:cont1_card", activity_uri="dyn:cont1_activity",
        )
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_continue_clicked()
        assert stub.state.workflow_mode == "continue"
        assert stub.state.parent_card_uri == "dyn:cont1_card"
        assert stub.state.parent_activity_uri == "dyn:cont1_activity"
        assert stub.state.parent_checkpoint_path == ckpt

    def test_continue_locks_then_unlocks_page_3(
        self, page_with_stub_wizard, monkeypatch, tmp_path,
    ):
        page, stub = page_with_stub_wizard
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        summary = CalibrationRunSummary(
            run_dir=tmp_path, run_name="cont2", method="PINN",
            is_ensemble=False, n_seeds=1,
            jc_params={"A": 350.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            mean_ccc=0.9, n_tests=10, is_active=True,
            timestamp="2026-05-22T10:00:00",
            card_uri="dyn:cont2_card", activity_uri="dyn:cont2_activity",
        )
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )

        training_page_calls: list[bool] = []
        class _StubTrainingPage:
            def set_view_mode(self, v):
                training_page_calls.append(v)
        stub.training_page = _StubTrainingPage()

        page._on_continue_clicked()
        # _apply_view_mode_all_pages(True) for the full lock, then the
        # explicit set_view_mode(False) on training_page to re-unlock it.
        assert stub.view_mode_calls == [True]
        assert training_page_calls == [False]

    def test_continue_navigates_to_training_config(
        self, page_with_stub_wizard, monkeypatch, tmp_path,
    ):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_TRAINING_CONFIG,
        )
        page, stub = page_with_stub_wizard
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        summary = CalibrationRunSummary(
            run_dir=tmp_path, run_name="cont3", method="PINN",
            is_ensemble=False, n_seeds=1,
            jc_params={"A": 350.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0},
            mean_ccc=0.9, n_tests=10, is_active=True,
            timestamp="2026-05-22T10:00:00",
            card_uri="dyn:cont3_card", activity_uri="dyn:cont3_activity",
        )
        page._on_run_selected(summary)
        monkeypatch.setattr(
            CalibrationState, "from_run_folder",
            classmethod(lambda cls, *_a, **_kw: CalibrationState()),
        )
        page._on_continue_clicked()
        assert page._next_target_id == PAGE_TRAINING_CONFIG
        assert stub.next_calls == 1


class TestResolveParentCheckpoint:

    def test_single_seed_direct_path(self, tmp_path):
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        summary = CalibrationRunSummary(
            run_dir=tmp_path, run_name="x", method="PINN", is_ensemble=False,
            n_seeds=1, jc_params={}, mean_ccc=None, n_tests=0,
            is_active=False, timestamp="", card_uri="", activity_uri="",
        )
        assert CalibrationLauncherPage._resolve_parent_checkpoint(summary) == ckpt

    def test_ensemble_median_seed_fallback(self, tmp_path):
        # Mirror the real on-disk layout: the ensemble run_dir lives at
        # ``<material>/ensemble/<run_name>/`` and the constituent seeds
        # live at ``<material>/single_seed/<seed_run>/`` — siblings two
        # levels up from the ensemble run, not nested inside it.
        material_root = tmp_path / "A356"
        ensemble_run = material_root / "ensemble" / "ens_001"
        ensemble_run.mkdir(parents=True)
        single_seed = material_root / "single_seed"
        single_seed.mkdir()
        for i in range(5):
            seed_dir = single_seed / f"seed{i:03d}"
            seed_dir.mkdir()
            (seed_dir / "checkpoint_final.pt").write_bytes(b"stub")
        summary = CalibrationRunSummary(
            run_dir=ensemble_run, run_name="ens_001", method="PINN",
            is_ensemble=True, n_seeds=5, jc_params={}, mean_ccc=None,
            n_tests=0, is_active=False, timestamp="", card_uri="",
            activity_uri="",
        )
        result = CalibrationLauncherPage._resolve_parent_checkpoint(summary)
        # Median index = 5 // 2 = 2 -> seed002
        assert result is not None
        assert result.parent.name == "seed002"

    def test_returns_none_when_no_checkpoint(self, tmp_path):
        summary = CalibrationRunSummary(
            run_dir=tmp_path, run_name="x", method="PINN", is_ensemble=False,
            n_seeds=1, jc_params={}, mean_ccc=None, n_tests=0,
            is_active=False, timestamp="", card_uri="", activity_uri="",
        )
        assert CalibrationLauncherPage._resolve_parent_checkpoint(summary) is None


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


# ============================================================================
# Build Ensemble action (post-hoc ensemble refactor, Phase 2)
# ============================================================================

def _fake_report(*, blockers=(), warnings=(), n_profiles=3):
    from dynamat.gui.widgets.analysis.strength_model_calibration.state._ensemble_eligibility import (
        EligibilityIssue,
        EligibilityReport,
    )
    from types import SimpleNamespace as NS
    report = EligibilityReport(
        profiles=[
            NS(run_name=f"JCPINN_A356_00{i}") for i in range(1, n_profiles + 1)
        ],
        issues=[
            *[EligibilityIssue("blocker", c, m) for c, m in blockers],
            *[EligibilityIssue("warning", c, m) for c, m in warnings],
        ],
    )
    return report


class TestBuildEnsembleAction:

    @staticmethod
    def _select(page, n=3):
        page._on_selection_changed([_make_summary(f"run{i}") for i in range(n)])

    @staticmethod
    def _patch_report(monkeypatch, report):
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration."
            "state._ensemble_eligibility.evaluate_ensemble_selection",
            lambda run_dirs: report,
        )

    def test_button_exposed(self, page):
        page._setup_ui()
        assert page._btn_build_ensemble is not None
        assert page._btn_build_ensemble.text() == "Build Ensemble"

    def test_disabled_below_two_selected(self, page):
        page._setup_ui()
        assert not page._btn_build_ensemble.isEnabled()
        page._on_selection_changed([_make_summary("only")])
        assert not page._btn_build_ensemble.isEnabled()

    def test_enabled_at_two_selected(self, page):
        page._setup_ui()
        self._select(page, n=2)
        assert page._btn_build_ensemble.isEnabled()

    def test_blockers_show_error_and_stop(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, _stub = page_with_stub_wizard
        self._select(page)
        self._patch_report(monkeypatch, _fake_report(
            blockers=[("material", "Members span different materials")],
        ))
        errors: list[tuple] = []
        monkeypatch.setattr(
            page, "show_error", lambda *a, **kw: errors.append(a),
        )
        started: list = []
        monkeypatch.setattr(page, "_start_ensemble_build", started.append)
        page._on_build_ensemble_clicked()
        assert errors and "materials" in errors[0][1]
        assert started == []

    def test_warnings_require_confirmation_no_aborts(
        self, page_with_stub_wizard, monkeypatch,
    ):
        from PyQt6.QtWidgets import QMessageBox
        page, _stub = page_with_stub_wizard
        self._select(page)
        self._patch_report(monkeypatch, _fake_report(
            warnings=[("dataset", "Members trained on different test sets")],
        ))
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **kw: QMessageBox.StandardButton.No),
        )
        started: list = []
        monkeypatch.setattr(page, "_start_ensemble_build", started.append)
        page._on_build_ensemble_clicked()
        assert started == []

    def test_warnings_confirmed_yes_starts_build(
        self, page_with_stub_wizard, monkeypatch,
    ):
        from PyQt6.QtWidgets import QMessageBox
        page, _stub = page_with_stub_wizard
        self._select(page)
        report = _fake_report(
            warnings=[("config", "Members differ in max_epochs")],
        )
        self._patch_report(monkeypatch, report)
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **kw: QMessageBox.StandardButton.Yes),
        )
        started: list = []
        monkeypatch.setattr(page, "_start_ensemble_build", started.append)
        page._on_build_ensemble_clicked()
        assert started == [report]

    def test_clean_report_starts_without_dialog(
        self, page_with_stub_wizard, monkeypatch,
    ):
        from PyQt6.QtWidgets import QMessageBox
        page, _stub = page_with_stub_wizard
        self._select(page)
        report = _fake_report()
        self._patch_report(monkeypatch, report)
        # Any dialog here is a failure — question() must never fire.
        monkeypatch.setattr(
            QMessageBox, "question",
            staticmethod(lambda *a, **kw: pytest.fail(
                "no confirmation expected for a warning-free report",
            )),
        )
        started: list = []
        monkeypatch.setattr(page, "_start_ensemble_build", started.append)
        page._on_build_ensemble_clicked()
        assert started == [report]

    def test_requires_at_least_two_selected(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, _stub = page_with_stub_wizard
        page._on_selection_changed([_make_summary("solo")])
        called: list = []
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration."
            "state._ensemble_eligibility.evaluate_ensemble_selection",
            lambda run_dirs: called.append(run_dirs),
        )
        page._on_build_ensemble_clicked()
        assert called == []


class TestBuildEnsembleWorkerWiring:
    """_start_ensemble_build → worker → state install (Phase 3)."""

    class _FakeWorker:
        """Records construction + start; never spawns a thread."""

        instances: list = []

        def __init__(self, member_dirs, ontology_manager, parent=None):
            self.member_dirs = list(member_dirs)
            self.ontology_manager = ontology_manager
            self.started = False
            type(self).instances.append(self)

        def start(self):
            self.started = True

        # Signal stand-ins: .connect recorders.
        class _Sig:
            def __init__(self):
                self.slots = []

            def connect(self, slot):
                self.slots.append(slot)

        def __getattr__(self, name):
            if name in ("progress", "finished_ok", "finished_error"):
                sig = self._Sig()
                setattr(self, name, sig)
                return sig
            raise AttributeError(name)

    @pytest.fixture
    def patched_worker(self, monkeypatch):
        self._FakeWorker.instances = []
        monkeypatch.setattr(
            "dynamat.gui.widgets.analysis.strength_model_calibration."
            "workers.ensemble_build_worker.EnsembleBuildWorker",
            self._FakeWorker,
        )
        return self._FakeWorker

    def test_start_spawns_worker_over_member_dirs(
        self, page_with_stub_wizard, patched_worker,
    ):
        from types import SimpleNamespace as NS
        page, _stub = page_with_stub_wizard
        report = NS(profiles=[
            NS(run_dir=Path("/runs/a"), run_name="a"),
            NS(run_dir=Path("/runs/b"), run_name="b"),
            NS(run_dir=Path("/runs/c"), run_name="c"),
        ])
        page._start_ensemble_build(report)
        assert len(patched_worker.instances) == 1
        worker = patched_worker.instances[0]
        assert worker.started
        assert worker.member_dirs == [
            Path("/runs/a"), Path("/runs/b"), Path("/runs/c"),
        ]
        assert page._ensemble_build_worker is worker
        # Armed off while running.
        assert not page._btn_build_ensemble.isEnabled()

    def test_double_start_refused_while_running(
        self, page_with_stub_wizard, patched_worker,
    ):
        from types import SimpleNamespace as NS
        page, _stub = page_with_stub_wizard
        report = NS(profiles=[NS(run_dir=Path("/runs/a"), run_name="a")])
        page._start_ensemble_build(report)
        page._start_ensemble_build(report)
        assert len(patched_worker.instances) == 1

    def test_finished_installs_state_and_navigates(
        self, page_with_stub_wizard,
    ):
        from dynamat.gui.widgets.analysis.strength_model_calibration.constants import (
            PAGE_EVALUATION,
        )
        page, stub = page_with_stub_wizard
        page._ensemble_build_worker = object()  # simulate running build
        built = CalibrationState()
        built.ensemble_members = [
            {"run_name": "a"}, {"run_name": "b"}, {"run_name": "c"},
        ]
        page._on_ensemble_build_finished(built)
        assert stub.state is built
        assert stub.propagate_calls == 1
        assert stub.view_mode_calls == [False]  # editable, unlike Load
        assert page._next_target_id == PAGE_EVALUATION
        assert stub.next_calls == 1
        assert page._ensemble_build_worker is None

    def test_failure_shows_error_and_stays(
        self, page_with_stub_wizard, monkeypatch,
    ):
        page, stub = page_with_stub_wizard
        page._ensemble_build_worker = object()
        errors: list = []
        monkeypatch.setattr(
            page, "show_error",
            lambda *a, **kw: errors.append((a, kw)),
        )
        page._on_ensemble_build_failed("traceback text")
        assert errors
        assert stub.next_calls == 0
        assert page._ensemble_build_worker is None
