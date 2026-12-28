"""Unit tests for ``FEABatchRunnerWidget`` push wiring + sim-run delete.

After a batch of SHPB FEA simulations finishes, the runner widget pushes
the FAIR artifacts of every run that wrote a bundle TTL (``Planned`` +
``Completed``) to the data hub via the shared
:func:`dynamat.gui.sync_ui.push_saved_paths` forwarder — so the SimRun
``*.ttl`` and ``processed/*_stress_strain.csv`` reach the hub on save
instead of waiting for app exit. The bulky, regenerable LS-DYNA solver
binaries in the same folder are excluded by the data-repo ``.gitignore``,
so the push is a small metadata+curve write.

These tests exercise ``_on_finished`` in isolation: the widget instance is
built with ``__new__`` (no Qt event loop / no ontology load) and only the
attributes the method reads are stubbed. ``push_saved_paths`` is patched at
the widget module to capture the forwarded ``(main_window, message,
paths)`` call.

Validates that:
- One push carries the run folders (``ttl_path.parent``) of every outcome
  that wrote a bundle TTL.
- Outcomes without a bundle TTL (``Failed`` / ``Skipped`` → ``ttl_path is
  None``) are excluded.
- No push happens at all when no run wrote a bundle.
- The comparison plot names the plotted specimen's material when it is
  export controlled.
- The push message reports the run count and the widget's ``main_window``
  is forwarded unchanged.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from dynamat.gui.widgets.analysis.shpb_sim import fea_batch_runner_widget
from dynamat.gui.widgets.analysis.shpb_sim.fea_batch_runner_widget import (
    FEABatchRunnerWidget,
)
from dynamat.mechanical.shpb.sim import MeshCandidate


def _outcome(specimen_id: str, status: str, ttl_path: Path | None) -> SimpleNamespace:
    """A minimal stand-in for ``SimRunOutcome`` carrying only the fields
    ``_on_finished`` reads (``status`` for the summary, ``ttl_path`` for the
    push)."""
    return SimpleNamespace(specimen_id=specimen_id, status=status, ttl_path=ttl_path)


@pytest.fixture
def widget():
    """A ``FEABatchRunnerWidget`` with ``__init__`` bypassed.

    Only the attributes ``_on_finished`` touches are populated, so no
    ``QApplication`` or ontology load is needed.
    """
    w = FEABatchRunnerWidget.__new__(FEABatchRunnerWidget)
    w._summary = Mock()              # only .setText is called
    w._current_plot_specimen = None  # skip the plot-refresh branch
    w.main_window = object()         # sentinel forwarded to the push
    return w


@pytest.fixture
def push_spy(monkeypatch):
    """Capture calls to the widget module's ``push_saved_paths``."""
    spy = Mock()
    monkeypatch.setattr(fea_batch_runner_widget, "push_saved_paths", spy)
    return spy


def test_the_plotted_specimen_gives_the_controlled_material(widget, monkeypatch):
    """For the warning before the comparison plot's data is exported."""
    asked = Mock(return_value=["Secret"])
    monkeypatch.setattr("dynamat.ontology.query.export_controlled_names", asked)
    widget.ontology_manager = object()
    widget._current_plot_specimen = "DYNML-SCX-0001"
    assert widget._controlled_materials() == ["Secret"]
    asked.assert_called_once_with(widget.ontology_manager, specimens=["DYNML-SCX-0001"])


class TestOnFinishedPush:
    def test_pushes_run_folders_for_outcomes_with_bundle(self, widget, push_spy, tmp_path):
        a = tmp_path / "DYNML-SS316-0001" / "DYNML-SS316-0001_SimRun_001"
        b = tmp_path / "DYNML-SS316-0002" / "DYNML-SS316-0002_SimRun_001"
        outcomes = [
            _outcome("DYNML-SS316-0001", "Completed", a / "DYNML-SS316-0001_SimRun_001.ttl"),
            _outcome("DYNML-SS316-0002", "Planned", b / "DYNML-SS316-0002_SimRun_001.ttl"),
        ]

        widget._on_finished(outcomes)

        push_spy.assert_called_once()
        _, _, paths = push_spy.call_args.args
        assert list(paths) == [a, b]

    def test_excludes_outcomes_without_bundle(self, widget, push_spy, tmp_path):
        done = tmp_path / "DYNML-SS316-0001_SimRun_001"
        outcomes = [
            _outcome("DYNML-SS316-0001", "Completed", done / "bundle.ttl"),
            _outcome("DYNML-SS316-0002", "Failed", None),
            _outcome("DYNML-SS316-0003", "Skipped", None),
        ]

        widget._on_finished(outcomes)

        push_spy.assert_called_once()
        _, _, paths = push_spy.call_args.args
        assert list(paths) == [done]

    def test_no_push_when_no_bundle_written(self, widget, push_spy):
        outcomes = [
            _outcome("DYNML-SS316-0001", "Failed", None),
            _outcome("DYNML-SS316-0002", "Skipped", None),
        ]

        widget._on_finished(outcomes)

        push_spy.assert_not_called()

    def test_message_reports_count_and_forwards_main_window(self, widget, push_spy, tmp_path):
        outcomes = [
            _outcome("DYNML-SS316-0001", "Completed", tmp_path / "r1" / "b.ttl"),
            _outcome("DYNML-SS316-0002", "Completed", tmp_path / "r2" / "b.ttl"),
        ]

        widget._on_finished(outcomes)

        main_window, message, _ = push_spy.call_args.args
        assert main_window is widget.main_window
        assert "2" in message

    def test_pushes_specimen_ttl_when_present(self, widget, push_spy, tmp_path):
        # The write appended a dyn:hasSimulation link to the specimen TTL,
        # which sits two levels up from the bundle: {specimen}/{run}/bundle.ttl.
        sdir = tmp_path / "DYNML-SS316-0001"
        run = sdir / "DYNML-SS316-0001_SimRun_001"
        run.mkdir(parents=True)
        specimen_ttl = sdir / "DYNML-SS316-0001_specimen.ttl"
        specimen_ttl.write_text("# specimen\n", encoding="utf-8")
        outcomes = [
            _outcome(
                "DYNML-SS316-0001", "Completed",
                run / "DYNML-SS316-0001_SimRun_001.ttl",
            ),
        ]

        widget._on_finished(outcomes)

        _, _, paths = push_spy.call_args.args
        assert run in paths
        assert specimen_ttl in paths


class TestDeleteSimRun:
    """``_on_delete_sim_run`` removes the run folder + strips the link."""

    @pytest.fixture
    def del_widget(self):
        w = FEABatchRunnerWidget.__new__(FEABatchRunnerWidget)
        w._current_plot_specimen = "DYNML-SS316-0001"
        w.ontology_manager = SimpleNamespace(
            namespace_manager=object(), bump_disk_reload_count=Mock(),
        )
        w._append_log = Mock()
        w._plot_specimen = Mock()
        w.main_window = object()
        return w

    def test_delete_calls_safe_delete_and_unlink(
        self, del_widget, push_spy, tmp_path, monkeypatch,
    ):
        sdir = tmp_path / "DYNML-SS316-0001"
        run = sdir / "DYNML-SS316-0001_SimRun_001"
        run.mkdir(parents=True)

        from dynamat import config as config_mod
        monkeypatch.setattr(config_mod.config, "resolve_specimen_dir", lambda sid: sdir)

        import PyQt6.QtWidgets as QtW
        monkeypatch.setattr(
            QtW.QInputDialog, "getItem",
            staticmethod(lambda *a, **k: ("DYNML-SS316-0001_SimRun_001", True)),
        )
        Yes = fea_batch_runner_widget.QMessageBox.StandardButton.Yes
        monkeypatch.setattr(
            fea_batch_runner_widget.QMessageBox, "question",
            staticmethod(lambda *a, **k: Yes),
        )
        from dynamat.gui.parsers import rdf_core, simulation_writer
        deleted, unlinked = [], []
        monkeypatch.setattr(rdf_core, "safe_delete_path", lambda p: deleted.append(p) or True)
        monkeypatch.setattr(
            rdf_core, "create_instance_uri",
            lambda local, ns: f"https://dynamat.utep.edu/ontology#{local.replace('-', '_')}",
        )
        monkeypatch.setattr(
            simulation_writer, "unlink_specimen_simulation",
            lambda om, sid, uri: unlinked.append((sid, uri)) or True,
        )

        del_widget._on_delete_sim_run()

        assert deleted == [run]
        assert unlinked == [(
            "DYNML-SS316-0001",
            "https://dynamat.utep.edu/ontology#DYNML_SS316_0001_SimRun_001",
        )]
        del_widget.ontology_manager.bump_disk_reload_count.assert_called_once()
        del_widget._plot_specimen.assert_called_once_with("DYNML-SS316-0001")
        # The run folder, and the specimen TTL that lost its link.
        push_spy.assert_called_once_with(
            del_widget.main_window, "sim: delete DYNML-SS316-0001_SimRun_001",
            [run, sdir / "DYNML-SS316-0001_specimen.ttl"],
        )

    def test_no_current_specimen_is_noop(self, del_widget, monkeypatch):
        del_widget._current_plot_specimen = None
        monkeypatch.setattr(
            fea_batch_runner_widget.QMessageBox, "information",
            staticmethod(lambda *a, **k: None),
        )
        from dynamat.gui.parsers import rdf_core
        called = []
        monkeypatch.setattr(rdf_core, "safe_delete_path", lambda p: called.append(p))

        del_widget._on_delete_sim_run()

        assert called == []


class TestVariantSelectionAndCount:
    """Mesh-variant checkbox selection + the run-count it implies."""

    @staticmethod
    def _cand(name: str, has_sets: bool) -> MeshCandidate:
        return MeshCandidate(
            bundle=Path(name), model_uri=None, source="batch",
            has_sets=has_sets, label=name,
        )

    @staticmethod
    def _check_item(checked: bool, *, checkable: bool):
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QTableWidgetItem
        item = QTableWidgetItem()
        flags = Qt.ItemFlag.ItemIsEnabled
        if checkable:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        item.setFlags(flags)
        item.setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )
        return item

    def _widget(self, variants, checks):
        from PyQt6.QtWidgets import QTableWidget
        w = FEABatchRunnerWidget.__new__(FEABatchRunnerWidget)
        w._variant_rows = variants
        table = QTableWidget(len(variants), 4)
        for i, (cand, chk) in enumerate(zip(variants, checks)):
            table.setItem(i, 0, self._check_item(chk, checkable=cand.has_sets))
        w._var_table = table
        return w

    def test_selected_variant_bundles_excludes_unchecked_and_no_sets(self, qtbot):
        variants = [
            self._cand("b1", True), self._cand("b2", True), self._cand("b3", False),
        ]
        w = self._widget(variants, [True, False, False])
        assert [b.name for b in w._selected_variant_bundles()] == ["b1"]

    def test_run_plan_size_cross_product(self, qtbot):
        variants = [self._cand("b1", True), self._cand("b2", True)]
        w = self._widget(variants, [True, True])
        w._selected_ready_ids = lambda: ["S1", "S2", "S3"]
        count, bundles = w._run_plan_size()
        assert count == 6
        assert len(bundles) == 2

    def test_run_plan_size_no_variants_is_per_specimen(self, qtbot):
        from PyQt6.QtWidgets import QTableWidget
        w = FEABatchRunnerWidget.__new__(FEABatchRunnerWidget)
        w._variant_rows = []
        w._var_table = QTableWidget(0, 4)
        w._selected_ready_ids = lambda: ["S1", "S2"]
        count, bundles = w._run_plan_size()
        assert count == 2
        assert bundles is None


class TestVerdictColour:
    """A ready specimen past its card's ranges reads amber, its warning in the tooltip (2026-12-27)."""

    @staticmethod
    def _filled(qtbot, *rows):
        from PyQt6.QtWidgets import QTableWidget
        w = FEABatchRunnerWidget.__new__(FEABatchRunnerWidget)
        w._rows = list(rows)
        w._row_by_specimen = {}
        w._table = QTableWidget(0, 7)
        w._update_run_count = lambda: None
        w._fill_table()
        return w._table

    @staticmethod
    def _row(specimen_id, *, is_ready=True, range_warnings=()):
        from dynamat.gui.widgets.analysis.shpb_sim import ReadinessRow
        return ReadinessRow(
            specimen_id=specimen_id, material="SS316", has_mesh_sets=True,
            mesh_source="specimen", has_card=True, has_processed=True,
            is_ready=is_ready,
            verdict="Ready, outside the card's ranges" if range_warnings else "Ready",
            warnings=list(range_warnings), range_warnings=list(range_warnings),
            issues=[] if is_ready else ["No mesh"])

    def test_colours(self, qtbot):
        warning = "The strain rate reaches 9800 /s on 85% of the loading window, ..."
        table = self._filled(
            qtbot, self._row("A"), self._row("B", range_warnings=(warning,)),
            self._row("C", is_ready=False))
        colours = [table.item(i, 6).foreground().color().name() for i in range(3)]
        assert colours == ["#2e7d32", "#b26a00", "#b00020"]
        assert table.item(1, 6).toolTip() == warning
