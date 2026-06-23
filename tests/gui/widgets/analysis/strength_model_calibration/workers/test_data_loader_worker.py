"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.workers.data_loader_worker.

``DataLoaderWorker`` is a :class:`QThread` that wraps
:class:`CalibrationExperimentLoader.load` so the SPARQL + CSV sweep
doesn't block the wizard's event loop. Tests invoke ``run()``
synchronously (not via ``start()``) and patch the loader class so
the heavy backend never executes.

Validates that:
- Construction wires every constructor argument onto the
  documented private attributes.
- The worker exposes the three documented signals
  (``finished_ok``, ``finished_error``, ``status``).
- ``run()`` happy path emits the documented status messages
  (``"Discovering tests..."``, ``"Loading data..."`` and the
  per-load summary) and finally emits ``finished_ok`` with the
  dataset object.
- ``run()`` failure path catches any exception, formats the
  traceback, and emits ``finished_error`` — the worker never
  raises into the Qt event loop.
- Loader is constructed with the ontology_manager; ``load()``
  receives the documented kwargs (material URI as positional,
  quality_measurement_criteria / quality_assessment_criteria /
  batch_uris / stress_drop_fraction as keyword).
- The summary status line carries the dataset's test counts.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.workers.data_loader_worker import (
    DataLoaderWorker,
)


# ============================================================================
# Stub loader — installed in place of CalibrationExperimentLoader
# ============================================================================

class _StubLoader:
    """Records construction + load() args for inspection."""

    instances: list["_StubLoader"] = []

    def __init__(self, om):
        self.om = om
        self.load_calls: list[dict] = []
        _StubLoader.instances.append(self)

    def load(self, material_uri, **kwargs):
        self.load_calls.append({"material_uri": material_uri, **kwargs})
        # Default response — minimal dataset shape (tests + manifest lists)
        return SimpleNamespace(
            tests=[1, 2, 3],     # 3 included
            manifest=[1, 2, 3, 4, 5],  # 5 discovered → 2 excluded
        )


class _RaisingLoader:
    """Raises on load() to exercise the finished_error branch."""

    def __init__(self, om):
        self.om = om

    def load(self, *args, **kwargs):
        raise RuntimeError("boom")


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def reset_stub():
    _StubLoader.instances.clear()
    yield
    _StubLoader.instances.clear()


@pytest.fixture
def patch_loader_ok(monkeypatch):
    """Swap CalibrationExperimentLoader for the recording stub."""
    import dynamat.ontology.query as _query
    monkeypatch.setattr(_query, "CalibrationExperimentLoader", _StubLoader)
    return _StubLoader


@pytest.fixture
def patch_loader_raises(monkeypatch):
    import dynamat.ontology.query as _query
    monkeypatch.setattr(_query, "CalibrationExperimentLoader", _RaisingLoader)


@pytest.fixture
def worker(qtbot):
    w = DataLoaderWorker(
        ontology_manager="OM_SENTINEL",
        material_uri="dyn:SS316",
        quality_measurement_criteria={"dyn:Metric_FBC_Plateau": (">=", 0.8)},
        quality_assessment_criteria={"dyn:ValidForPlasticFlow": True},
        stress_drop_fraction=0.3,
        batch_uris=["dyn:Batch1"],
    )
    yield w
    # QThread cleanup
    if w.isRunning():
        w.quit()
        w.wait()


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_attrs_wired(self, worker):
        assert worker._om == "OM_SENTINEL"
        assert worker._material_uri == "dyn:SS316"
        assert worker._qm_criteria == {"dyn:Metric_FBC_Plateau": (">=", 0.8)}
        assert worker._qa_criteria == {"dyn:ValidForPlasticFlow": True}
        assert worker._stress_drop_fraction == pytest.approx(0.3)
        assert worker._batch_uris == ["dyn:Batch1"]

    def test_optional_args_default_to_none(self, qtbot):
        w = DataLoaderWorker(ontology_manager="OM", material_uri="dyn:X")
        try:
            assert w._qm_criteria is None
            assert w._qa_criteria is None
            assert w._stress_drop_fraction is None
            assert w._batch_uris is None
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_signals_exposed(self, worker):
        # pyqtSignals are class-level attributes
        assert hasattr(worker, "finished_ok")
        assert hasattr(worker, "finished_error")
        assert hasattr(worker, "status")


# ============================================================================
# run() — happy path
# ============================================================================

class TestRunHappy:

    def test_finished_ok_emits_dataset(self, worker, patch_loader_ok, qtbot):
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()  # direct call — synchronous
        dataset = blocker.args[0]
        assert dataset.tests == [1, 2, 3]
        assert dataset.manifest == [1, 2, 3, 4, 5]

    def test_status_messages_in_order(self, worker, patch_loader_ok, qtbot):
        received: list[str] = []
        worker.status.connect(lambda msg: received.append(msg))
        worker.run()
        # First two status lines are the documented "Discovering" /
        # "Loading" pair; the final one is the summary.
        assert len(received) == 3
        assert "Discovering" in received[0]
        assert "Loading" in received[1]

    def test_summary_includes_counts(self, worker, patch_loader_ok, qtbot):
        received: list[str] = []
        worker.status.connect(lambda msg: received.append(msg))
        worker.run()
        summary = received[-1]
        # 3 tests / 5 discovered / 2 excluded
        assert "3" in summary
        assert "5" in summary
        assert "2" in summary

    def test_loader_receives_documented_kwargs(self, worker, patch_loader_ok):
        worker.run()
        assert len(patch_loader_ok.instances) == 1
        loader = patch_loader_ok.instances[0]
        assert loader.om == "OM_SENTINEL"
        assert len(loader.load_calls) == 1
        call = loader.load_calls[0]
        assert call["material_uri"] == "dyn:SS316"
        assert call["model"] == "johnson_cook"  # default family
        assert call["quality_measurement_criteria"] == {"dyn:Metric_FBC_Plateau": (">=", 0.8)}
        assert call["quality_assessment_criteria"] == {"dyn:ValidForPlasticFlow": True}
        assert call["batch_uris"] == ["dyn:Batch1"]
        assert call["stress_drop_fraction"] == pytest.approx(0.3)

    def test_model_family_threaded_to_loader(self, qtbot, patch_loader_ok):
        w = DataLoaderWorker(
            ontology_manager="OM", material_uri="dyn:SS316",
            model_family="zerilli_armstrong",
        )
        w.run()
        assert patch_loader_ok.instances[0].load_calls[0]["model"] == "zerilli_armstrong"


# ============================================================================
# run() — failure path
# ============================================================================

class TestRunFailure:

    def test_exception_emits_finished_error(self, worker, patch_loader_raises, qtbot):
        with qtbot.waitSignal(worker.finished_error, timeout=2000) as blocker:
            worker.run()  # should not raise
        traceback_str = blocker.args[0]
        assert "RuntimeError" in traceback_str
        assert "boom" in traceback_str

    def test_failure_does_not_emit_finished_ok(self, worker, patch_loader_raises, qtbot):
        received: list[Any] = []
        worker.finished_ok.connect(lambda payload: received.append(payload))
        worker.run()
        assert received == []
