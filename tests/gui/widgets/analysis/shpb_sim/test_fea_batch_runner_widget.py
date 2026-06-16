"""Unit tests for the hub-push wiring in ``FEABatchRunnerWidget._on_finished``.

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
