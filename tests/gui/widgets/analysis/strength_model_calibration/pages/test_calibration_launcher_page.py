"""Unit tests for CalibrationLauncherPage (Page 0).

The launcher hosts a material combo, the
:class:`CalibrationBrowsePanel` widget, and four workflow buttons.
Tests cover construction, the panel wiring, the action-button enable
state (gated on selection), and the material-combo population path.
Action bodies themselves are skeleton in Wave 3.2; full New/Load
wiring lands in Wave 3.3 and is tested there.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.pages import (
    calibration_launcher_page as CLP,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.pages.calibration_launcher_page import (
    CalibrationLauncherPage,
    _empty_query_fn,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    calibration_writer as cw,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    ensemble_merge as EM,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
    CalibrationState,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.widgets.calibration_browse_panel import (
    CalibrationRunSummary,
)

DYN = "https://dynamat.utep.edu/ontology#"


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
        metrics={"CCC": 0.95},
        n_tests=13,
        is_active=True,
        timestamp="2026-05-22T10:00:00",
        card_uri=f"dyn:{run_name}_card",
        activity_uri=f"dyn:{run_name}_activity",
        card_digest="5a" * 32,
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


class TestSetActiveAction:
    """Set / Clear Active — the post-run promotion (2026-08-07).

    The Export page's "Mark as active" checkbox only fires at write
    time, so this button is the only way to move ``dyn:isActive``
    afterwards — and that flag is the sole input to the FEA deck
    builder's card selection.  These tests pin the label-follows-
    selection contract, the deck-readiness guard, and the fact that
    every path is confirm-gated.
    """

    def _page(self, qtbot, state, stub_om, summary):
        p = CalibrationLauncherPage(state, stub_om)
        qtbot.addWidget(p)
        p._setup_ui()
        p._on_run_selected(summary)
        return p

    @staticmethod
    def _accept(monkeypatch, *, yes: bool = True) -> None:
        button = (
            CLP.QMessageBox.StandardButton.Yes if yes
            else CLP.QMessageBox.StandardButton.No
        )
        monkeypatch.setattr(
            CLP.QMessageBox, "question", staticmethod(lambda *a, **kw: button),
        )

    @staticmethod
    def _capture_writer(monkeypatch) -> list[tuple]:
        calls: list[tuple] = []

        def _stub(run_dir, *, active=True):
            calls.append((run_dir, active))
            return 1 if active else 0

        monkeypatch.setattr(cw, "set_run_active", _stub)
        return calls

    def test_button_disabled_without_selection(self, page):
        page._setup_ui()
        assert page._btn_active is not None
        assert not page._btn_active.isEnabled()
        assert page._btn_active.text() == CLP._SET_ACTIVE_LABEL

    def test_label_reads_clear_for_the_active_run(self, qtbot, state, stub_om):
        p = self._page(qtbot, state, stub_om, _make_summary())  # is_active=True
        assert p._btn_active.text() == CLP._CLEAR_ACTIVE_LABEL
        assert p._btn_active.isEnabled()

    def test_label_reads_set_for_an_inactive_run(self, qtbot, state, stub_om):
        summary = replace(_make_summary(), is_active=False)
        p = self._page(qtbot, state, stub_om, summary)
        assert p._btn_active.text() == CLP._SET_ACTIVE_LABEL

    def test_promote_calls_writer_with_active_true(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        summary = replace(_make_summary(), is_active=False)
        p = self._page(qtbot, state, stub_om, summary)
        self._accept(monkeypatch)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == [(summary.run_dir, True)]
        stub_om.bump_disk_reload_count.assert_called_once()

    def test_clear_calls_writer_with_active_false(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        summary = _make_summary()  # is_active=True
        p = self._page(qtbot, state, stub_om, summary)
        self._accept(monkeypatch)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == [(summary.run_dir, False)]

    def test_declining_the_confirm_writes_nothing(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        summary = replace(_make_summary(), is_active=False)
        p = self._page(qtbot, state, stub_om, summary)
        self._accept(monkeypatch, yes=False)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == []

    def test_card_missing_a_deck_parameter_is_refused(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """A JC card without C would build no deck — block the promotion.

        Promoting it would leave the batch runner reporting "no usable
        active calibration card" while this table shows a filled Active
        glyph, which is exactly the confusion the Card column now names.
        """
        summary = replace(
            _make_summary(), is_active=False,
            jc_params={"A": 350.0, "B": 100.0, "n": 0.3},   # no C
        )
        p = self._page(qtbot, state, stub_om, summary)
        errors: list[tuple] = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        self._accept(monkeypatch)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == []
        assert errors and "Deck-Ready" in errors[0][0]

    def test_unknown_model_key_is_refused(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        summary = replace(
            _make_summary(), is_active=False, model_key="not_a_model",
        )
        p = self._page(qtbot, state, stub_om, summary)
        errors: list[tuple] = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        self._accept(monkeypatch)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == []
        assert errors

    def test_clear_is_not_deck_ready_gated(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """A material with no active card is legitimate, so clearing an
        incomplete card must still work."""
        summary = replace(_make_summary(), jc_params={})  # is_active=True
        p = self._page(qtbot, state, stub_om, summary)
        self._accept(monkeypatch)
        calls = self._capture_writer(monkeypatch)
        p._on_active_clicked()
        assert calls == [(summary.run_dir, False)]

    def test_writer_failure_surfaces_and_skips_the_reload(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        summary = replace(_make_summary(), is_active=False)
        p = self._page(qtbot, state, stub_om, summary)
        self._accept(monkeypatch)

        def _boom(run_dir, *, active=True):
            raise FileNotFoundError("no parameter card")

        monkeypatch.setattr(cw, "set_run_active", _boom)
        errors: list[tuple] = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        p._on_active_clicked()
        assert errors
        stub_om.bump_disk_reload_count.assert_not_called()


class TestMergeIntoEnsemble:
    """Merge is the launcher's only multi-selection action.

    An ensemble is a median over independently trained networks, so the
    page must not let a selection that cannot form one reach the engine
    — and must not silently waive a mismatch either. The override path
    exists, but it is a question, never a default.
    """

    def _page_with_selection(self, qtbot, state, stub_om, summaries, user="dyn:User_Test"):
        p = CalibrationLauncherPage(state, stub_om)
        qtbot.addWidget(p)
        p._setup_ui()
        p._browse_panel.selected_summaries = lambda: list(summaries)
        # The merge needs a selected user (the ensemble records its
        # creator; review finding H8), read from the wizard.
        p.wizard = lambda: SimpleNamespace(get_current_user=lambda: user)
        p._update_action_buttons()
        return p

    def test_no_user_blocks_the_merge_with_a_message(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3), user=None)
        monkeypatch.setattr(
            EM, "check_mergeable", lambda *a, **kw: EM.MergeVerdict(ok=True),
        )
        calls: list = []
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble", lambda *a, **kw: calls.append(kw),
        )
        warnings: list = []
        monkeypatch.setattr(p, "show_warning", lambda *a, **kw: warnings.append(a))
        p._on_merge_clicked()
        assert calls == []
        assert warnings and warnings[0][0] == "No User Selected"

    @staticmethod
    def _runs(n=3, **over):
        return [
            replace(_make_summary(f"run{i}"), is_active=False, **over)
            for i in range(n)
        ]

    def test_disabled_below_the_minimum(self, qtbot, state, stub_om):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(2))
        assert not p._btn_merge.isEnabled()

    def test_enabled_at_the_minimum(self, qtbot, state, stub_om):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        assert p._btn_merge.isEnabled()

    def test_ensembles_do_not_count_toward_the_minimum(
        self, qtbot, state, stub_om,
    ):
        """An ensemble cannot be a member of another ensemble."""
        runs = self._runs(2) + [replace(_make_summary("ens"), is_ensemble=True)]
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        assert not p._btn_merge.isEnabled()

    def test_structural_block_is_refused_outright(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        blocked = EM.MergeVerdict(ok=False, blockers=["Mixed materials: a, b."])
        monkeypatch.setattr(EM, "check_mergeable", lambda *a, **kw: blocked)
        merged: list = []
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble",
            lambda *a, **kw: merged.append(kw) or (Path("/x"), None),
        )
        errors: list = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        p._on_merge_clicked()
        assert merged == []
        assert errors and "Mixed materials" in errors[0][1]

    def test_comparability_block_offers_an_override(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        strict = EM.MergeVerdict(ok=False, blockers=["Mixed bounds cards: x, y."])
        relaxed = EM.MergeVerdict(ok=True)
        monkeypatch.setattr(
            EM, "check_mergeable",
            lambda *a, **kw: relaxed if kw.get("allow_mismatch") else strict,
        )
        calls: list = []
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble",
            lambda *a, **kw: (calls.append(kw), (Path("/calib/ENS_001"), None))[1],
        )
        monkeypatch.setattr(
            CLP.QMessageBox, "question",
            staticmethod(lambda *a, **kw: CLP.QMessageBox.StandardButton.Yes),
        )
        p._on_merge_clicked()
        assert len(calls) == 1
        assert calls[0]["allow_mismatch"] is True

    def test_declining_the_override_merges_nothing(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        strict = EM.MergeVerdict(ok=False, blockers=["Mixed bounds cards: x, y."])
        monkeypatch.setattr(
            EM, "check_mergeable",
            lambda *a, **kw: EM.MergeVerdict(ok=True) if kw.get("allow_mismatch")
            else strict,
        )
        calls: list = []
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble",
            lambda *a, **kw: calls.append(kw),
        )
        monkeypatch.setattr(
            CLP.QMessageBox, "question",
            staticmethod(lambda *a, **kw: CLP.QMessageBox.StandardButton.No),
        )
        p._on_merge_clicked()
        assert calls == []

    def test_clean_merge_needs_no_confirmation(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        monkeypatch.setattr(
            EM, "check_mergeable", lambda *a, **kw: EM.MergeVerdict(ok=True),
        )
        calls: list = []
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble",
            lambda *a, **kw: (calls.append(kw), (Path("/calib/ENS_001"), None))[1],
        )

        def _no_dialog(*a, **kw):
            raise AssertionError("a conforming merge must not prompt")

        monkeypatch.setattr(CLP.QMessageBox, "question", staticmethod(_no_dialog))
        p._on_merge_clicked()
        assert calls[0]["allow_mismatch"] is False
        stub_om.bump_disk_reload_count.assert_called_once()

    def test_merged_ensemble_is_not_promoted(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """Promotion stays a separate, deliberate act."""
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        monkeypatch.setattr(
            EM, "check_mergeable", lambda *a, **kw: EM.MergeVerdict(ok=True),
        )
        monkeypatch.setattr(
            EM, "merge_runs_into_ensemble",
            lambda *a, **kw: (Path("/calib/ENS_001"), None),
        )
        promoted: list = []
        monkeypatch.setattr(cw, "set_run_active", lambda *a, **kw: promoted.append(a))
        p._on_merge_clicked()
        assert promoted == []

    def test_engine_failure_surfaces(self, qtbot, state, stub_om, monkeypatch):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        monkeypatch.setattr(
            EM, "check_mergeable", lambda *a, **kw: EM.MergeVerdict(ok=True),
        )

        def _boom(*a, **kw):
            raise RuntimeError("only 2 of 3 members reconstructed")

        monkeypatch.setattr(EM, "merge_runs_into_ensemble", _boom)
        errors: list = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        p._on_merge_clicked()
        assert errors and "reconstructed" in errors[0][1]


def _held_tree(tmp_path: Path, names: list[str]) -> Path:
    """A scratch data tree with a simulation naming each run in *names*."""
    for n, name in enumerate(names):
        sim = tmp_path / "specimens" / f"S{n}_SimRun_1" / "sim.ttl"
        sim.parent.mkdir(parents=True)
        sim.write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            f"dyn:SIM_{n} prov:used dyn:{name}_CalibCard .\n",
            encoding="utf-8",
        )
    single = tmp_path / "calibration" / "SS316" / "single_seed"
    single.mkdir(parents=True, exist_ok=True)
    return single


class TestDeleteRuns:
    """Delete is the launcher's second multi-row action (2026-08-11).

    It acts on the whole selection, not the cursor row, so these tests
    pin: the count-carrying button label, the two-dialog gate a
    multi-row delete goes through, the ``prov:hadMember`` block and the
    one case a multi-row selection releases it, the ensembles-first
    ordering, and per-run failure reporting.
    """

    @staticmethod
    def _wire_ns(om) -> None:
        """Real URI helpers on the stub — a MagicMock returns one shared
        sentinel for every call, which would make every card look like
        every other and silently pass the exemption check."""
        om.namespace_manager = SimpleNamespace(
            resolve_prefixed_uri=lambda u: f"{DYN}{str(u).split(':')[-1]}",
            extract_local_name=lambda u: str(u).rsplit("#", 1)[-1],
        )

    def _page_with_selection(self, qtbot, state, stub_om, summaries):
        self._wire_ns(stub_om)
        p = CalibrationLauncherPage(state, stub_om)
        qtbot.addWidget(p)
        p._setup_ui()
        p._browse_panel.selected_summaries = lambda: list(summaries)
        p._selected_summary = summaries[0] if summaries else None
        p._update_action_buttons()
        return p

    @staticmethod
    def _runs(n=3, **over):
        return [
            replace(_make_summary(f"run{i}"), is_active=False, **over)
            for i in range(n)
        ]

    @staticmethod
    def _accept(monkeypatch, *, question=True, warning=True) -> None:
        """Answer both confirm dialogs.  ``warning`` is the second,
        multi-row-only gate."""
        yes = CLP.QMessageBox.StandardButton.Yes
        no = CLP.QMessageBox.StandardButton.No
        monkeypatch.setattr(
            CLP.QMessageBox, "question",
            staticmethod(lambda *a, **kw: yes if question else no),
        )
        monkeypatch.setattr(
            CLP.QMessageBox, "warning",
            staticmethod(lambda *a, **kw: yes if warning else no),
        )

    @staticmethod
    def _capture_deletes(monkeypatch, *, failing: set[str] | None = None) -> list[Path]:
        """Record every ``safe_delete_path`` call; raise for named dirs."""
        from dynamat.gui.parsers import rdf_core

        calls: list[Path] = []
        failing = failing or set()

        def _stub(path):
            calls.append(Path(path))
            if Path(path).name in failing:
                raise OSError("in use by another process")
            return True

        monkeypatch.setattr(rdf_core, "safe_delete_path", _stub)
        return calls

    @staticmethod
    def _stub_blockers(monkeypatch, referrers) -> None:
        from dynamat.ontology import query as OQ

        monkeypatch.setattr(
            OQ, "ensembles_referencing_any", lambda om, uris: list(referrers),
        )

    @staticmethod
    def _referrer(ensemble_card: str, member_card: str):
        from dynamat.ontology.query.reference_check import Referrer

        return Referrer(
            referrer_uri=f"{DYN}{ensemble_card}",
            file=Path("/tmp/ens.ttl"),
            predicate="prov:hadMember",
            target_uri=f"{DYN}{member_card}",
        )

    # -- button state -------------------------------------------------

    def test_button_disabled_without_selection(self, page):
        page._setup_ui()
        assert not page._btn_delete.isEnabled()
        assert page._btn_delete.text() == CLP._DELETE_LABEL

    def test_label_stays_singular_for_one_run(self, qtbot, state, stub_om):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(1))
        assert p._btn_delete.isEnabled()
        assert p._btn_delete.text() == CLP._DELETE_LABEL

    def test_label_carries_the_count_for_a_multi_row_selection(
        self, qtbot, state, stub_om,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(4))
        assert p._btn_delete.text() == "Delete 4 Runs"

    # -- records that still name a doomed run -------------------------

    @staticmethod
    def _named_runs(tmp_path, names, *, named):
        single = _held_tree(tmp_path, named)
        return [
            replace(_make_summary(name), run_dir=single / name, is_active=False)
            for name in names
        ]

    def test_the_dialog_names_the_records_and_the_held_number(
        self, qtbot, state, stub_om, monkeypatch, tmp_path,
    ):
        runs = self._named_runs(tmp_path, ["JCPINN_SS316_003"], named=["JCPINN_SS316_003"])
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        self._stub_blockers(monkeypatch, [])
        texts = []
        monkeypatch.setattr(
            CLP.QMessageBox, "question",
            staticmethod(lambda *a, **kw: texts.append(a[2]) or CLP.QMessageBox.StandardButton.Yes),
        )
        calls = self._capture_deletes(monkeypatch)
        monkeypatch.setattr(CLP, "push_saved_paths", MagicMock())
        p._on_delete_clicked()
        text, = texts
        assert "JCPINN_SS316_003 — 1 record: S0_SimRun_1/sim.ttl" in text
        assert "stays held" in text
        assert calls == [runs[0].run_dir]  # a warning, not a block

    def test_a_link_inside_the_selection_is_not_named(
        self, qtbot, state, stub_om, monkeypatch, tmp_path,
    ):
        runs = self._named_runs(
            tmp_path, ["JCPINN_SS316_003", "JCPINN_SS316_004"], named=[],
        )
        fork = runs[1].run_dir
        fork.mkdir()
        (fork / "card.ttl").write_text(
            "@prefix dyn: <https://dynamat.utep.edu/ontology#> .\n"
            "@prefix prov: <http://www.w3.org/ns/prov#> .\n"
            "dyn:JCPINN_SS316_004_CalibCard prov:wasDerivedFrom dyn:JCPINN_SS316_003_CalibCard .\n",
            encoding="utf-8",
        )
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        assert p._held_numbers_note(runs) == ""
        assert "JCPINN_SS316_003" in p._held_numbers_note(runs[:1])

    # -- the delete itself --------------------------------------------

    def test_no_selection_is_a_noop(self, qtbot, state, stub_om, monkeypatch):
        p = self._page_with_selection(qtbot, state, stub_om, [])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert calls == []

    def test_every_selected_run_is_deleted(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        runs = self._runs(3)
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch)
        push = MagicMock()
        monkeypatch.setattr(CLP, "push_saved_paths", push)
        p._on_delete_clicked()
        assert calls == [Path(s.run_dir) for s in runs]
        stub_om.bump_disk_reload_count.assert_called_once()
        push.assert_called_once_with(None, "calibration: delete 3 runs", calls)

    def test_multi_delete_needs_the_second_confirmation(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch, question=True, warning=False)
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert calls == []

    def test_declining_the_first_dialog_deletes_nothing(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(3))
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch, question=False)
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert calls == []

    def test_single_delete_is_asked_only_once(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """The extra warning is the multi-row surcharge; one run keeps
        the original single dialog."""
        p = self._page_with_selection(qtbot, state, stub_om, self._runs(1))
        self._stub_blockers(monkeypatch, [])
        monkeypatch.setattr(
            CLP.QMessageBox, "question",
            staticmethod(lambda *a, **kw: CLP.QMessageBox.StandardButton.Yes),
        )

        def _unexpected(*a, **kw):
            raise AssertionError("a single-run delete must not double-prompt")

        monkeypatch.setattr(CLP.QMessageBox, "warning", staticmethod(_unexpected))
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert len(calls) == 1

    # -- prov:hadMember rule ------------------------------------------

    def test_member_held_by_a_surviving_ensemble_is_blocked(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        runs = self._runs(2)
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        self._stub_blockers(monkeypatch, [
            self._referrer("Ens_001_card", "run1_card"),
        ])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch)
        errors: list = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        p._on_delete_clicked()
        assert calls == []
        assert errors and "run1" in errors[0][1] and "Ens_001_card" in errors[0][1]

    def test_ensemble_in_the_same_selection_releases_its_member(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """Otherwise "select every run, delete" could never succeed on a
        material that has ever been merged."""
        member = replace(_make_summary("run1"), is_active=False)
        ensemble = replace(
            _make_summary("Ens_001"), is_active=False, is_ensemble=True,
        )
        p = self._page_with_selection(qtbot, state, stub_om, [member, ensemble])
        self._stub_blockers(monkeypatch, [
            self._referrer("Ens_001_card", "run1_card"),
        ])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert set(calls) == {Path(member.run_dir), Path(ensemble.run_dir)}

    def test_ensembles_go_before_their_members(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        """A part-way failure must never leave a surviving ensemble
        pointing at a card that is already gone."""
        member = replace(_make_summary("run1"), is_active=False)
        ensemble = replace(
            _make_summary("Ens_001"), is_active=False, is_ensemble=True,
        )
        p = self._page_with_selection(qtbot, state, stub_om, [member, ensemble])
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch)
        p._on_delete_clicked()
        assert calls == [Path(ensemble.run_dir), Path(member.run_dir)]

    # -- failure reporting --------------------------------------------

    def test_a_failed_run_does_not_abort_the_rest(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        runs = self._runs(3)
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch)
        calls = self._capture_deletes(monkeypatch, failing={"run1"})
        push = MagicMock()
        monkeypatch.setattr(CLP, "push_saved_paths", push)
        errors: list = []
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: errors.append(a))
        p._on_delete_clicked()
        assert calls == [Path(s.run_dir) for s in runs]     # all attempted
        assert errors and errors[0][0] == "Delete Incomplete"
        assert "Deleted 2 run(s); 1 could not" in errors[0][1]
        # The two that went are pushed; the one still on disk is not.
        assert [d.name for d in push.call_args.args[2]] == ["run0", "run2"]
        stub_om.bump_disk_reload_count.assert_called_once()

    def test_total_failure_skips_the_reload(
        self, qtbot, state, stub_om, monkeypatch,
    ):
        runs = self._runs(2)
        p = self._page_with_selection(qtbot, state, stub_om, runs)
        self._stub_blockers(monkeypatch, [])
        self._accept(monkeypatch)
        self._capture_deletes(monkeypatch, failing={"run0", "run1"})
        monkeypatch.setattr(p, "show_error", lambda *a, **kw: None)
        p._on_delete_clicked()
        stub_om.bump_disk_reload_count.assert_not_called()


class TestFormatRunList:
    """The confirm dialog names runs up to a cap, then counts the rest."""

    def test_short_selection_lists_every_run(self):
        runs = [_make_summary(f"run{i}") for i in range(3)]
        text = CLP._format_run_list(runs)
        assert text.count("•") == 3
        assert "more" not in text

    def test_long_selection_truncates_with_a_count(self):
        n = CLP._DELETE_LIST_LIMIT + 5
        runs = [_make_summary(f"run{i}") for i in range(n)]
        text = CLP._format_run_list(runs)
        assert text.count("•") == CLP._DELETE_LIST_LIMIT
        assert "and 5 more" in text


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
            metrics={"CCC": 0.9}, n_tests=10, is_active=True,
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
            metrics={"CCC": 0.9}, n_tests=10, is_active=True,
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
        # The summary read no card values: no checksum, not an empty one.
        assert stub.state.parent_card_digest is None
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
            metrics={"CCC": 0.9}, n_tests=10, is_active=True,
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
            metrics={"CCC": 0.9}, n_tests=10, is_active=True,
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
            n_seeds=1, jc_params={}, metrics={}, n_tests=0,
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
            is_ensemble=True, n_seeds=5, jc_params={}, metrics={},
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
            n_seeds=1, jc_params={}, metrics={}, n_tests=0,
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
        self.input_check_shown_after_next = 0

    def _show_input_check(self):
        self.input_check_shown_after_next = self.next_calls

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
        # The parent's values as read now, for the new card's derivation.
        assert stub.state.parent_card_digest == summary.card_digest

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
