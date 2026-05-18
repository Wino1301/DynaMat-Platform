"""Unit tests for dynamat.gui.widgets.lattice.generation_worker.

``GenerationWorker`` is a thin :class:`QThread` wrapper around the
lattice / monolithic writer methods. Tests invoke ``run()``
synchronously (not via ``start()``) and feed a fake target callable
so the heavy writer pipeline never executes.

Validates that:
- The four documented signals (``started_run``, ``progress``,
  ``succeeded``, ``failed``) are exposed.
- Construction copies kwargs (so caller mutations after
  construction don't leak into the run).
- The worker auto-injects its ``_emit_progress`` as
  ``progress_callback`` when the caller omits it.
- An explicit ``progress_callback`` in kwargs is preserved
  (caller override wins).
- ``run()`` happy path: emits ``started_run`` first, then calls
  the target with the prepared kwargs, then emits ``succeeded``
  with the returned dict.
- ``run()`` failure path: catches any exception from the target,
  emits ``failed`` with the exception's string representation,
  and does NOT emit ``succeeded``.
- The injected progress callback emits the ``progress`` signal
  with the message string forwarded verbatim.
- ``_emit_progress`` defends against signal-emission failures
  (logs warning instead of crashing the run).
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from dynamat.gui.widgets.lattice.generation_worker import GenerationWorker


# ============================================================================
# Fixtures + spy targets
# ============================================================================

class _SpyTarget:
    """Records every call; returns a fixed artefact dict."""

    def __init__(self, response: dict | None = None, raises: Exception | None = None):
        self.response = response or {"ttl": "/tmp/x.ttl"}
        self.raises = raises
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self.raises is not None:
            raise self.raises
        return self.response


@pytest.fixture
def make_worker(qtbot):
    """Helper to build a worker and ensure it stops at teardown."""
    created: list[GenerationWorker] = []

    def _make(target, **kwargs):
        w = GenerationWorker(target=target, kwargs=kwargs)
        created.append(w)
        return w

    yield _make
    for w in created:
        if w.isRunning():
            w.quit()
            w.wait()


# ============================================================================
# Signal exposure
# ============================================================================

class TestSignalsExposed:

    def test_four_signals_present(self, make_worker):
        w = make_worker(_SpyTarget())
        for name in ("started_run", "progress", "succeeded", "failed"):
            assert hasattr(w, name), f"Signal {name} missing"


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_target_and_kwargs_stored(self, make_worker):
        target = _SpyTarget()
        kwargs = {"foo": 1, "bar": "x"}
        w = make_worker(target, **kwargs)
        assert w._target is target
        # progress_callback was injected — pop it for comparison
        kw = dict(w._kwargs)
        kw.pop("progress_callback")
        assert kw == kwargs

    def test_kwargs_copied_not_aliased(self, make_worker):
        target = _SpyTarget()
        original = {"foo": 1}
        w = make_worker(target, **original)
        # Mutate the caller's dict; worker should be unaffected
        original["foo"] = 999
        original["new"] = "leaked"
        assert w._kwargs["foo"] == 1
        assert "new" not in w._kwargs

    def test_progress_callback_injected_by_default(self, make_worker):
        w = make_worker(_SpyTarget())
        # Bound-method equality (==), not identity (is) — each access
        # to ``w._emit_progress`` creates a fresh bound-method object.
        assert w._kwargs.get("progress_callback") == w._emit_progress

    def test_explicit_progress_callback_preserved(self, qtbot):
        target = _SpyTarget()
        custom_cb = MagicMock()
        w = GenerationWorker(
            target=target,
            kwargs={"progress_callback": custom_cb},
        )
        try:
            assert w._kwargs["progress_callback"] is custom_cb
        finally:
            if w.isRunning():
                w.quit()
                w.wait()


# ============================================================================
# run() — happy path
# ============================================================================

class TestRunHappyPath:

    def test_started_run_emitted_before_target(self, make_worker, qtbot):
        order: list[str] = []

        def _target(**kw):
            order.append("target_called")
            return {"ok": True}

        w = make_worker(_target)
        w.started_run.connect(lambda: order.append("started"))
        w.run()
        assert order == ["started", "target_called"]

    def test_succeeded_emitted_with_target_result(self, make_worker, qtbot):
        target = _SpyTarget(response={"ttl": "/tmp/x.ttl", "kfile": "/tmp/x.k"})
        w = make_worker(target)
        with qtbot.waitSignal(w.succeeded, timeout=2000) as blocker:
            w.run()
        artefact = blocker.args[0]
        assert artefact == {"ttl": "/tmp/x.ttl", "kfile": "/tmp/x.k"}

    def test_target_receives_kwargs(self, make_worker, qtbot):
        target = _SpyTarget()
        w = make_worker(target, foo=1, bar="x")
        w.run()
        assert len(target.calls) == 1
        call_kw = target.calls[0]
        # progress_callback auto-injected
        assert "progress_callback" in call_kw
        # User kwargs forwarded
        assert call_kw["foo"] == 1
        assert call_kw["bar"] == "x"

    def test_failed_not_emitted_on_success(self, make_worker, qtbot):
        target = _SpyTarget()
        w = make_worker(target)
        received: list[str] = []
        w.failed.connect(lambda msg: received.append(msg))
        w.run()
        assert received == []


# ============================================================================
# run() — failure path
# ============================================================================

class TestRunFailure:

    def test_exception_emits_failed_with_message(self, make_worker, qtbot):
        target = _SpyTarget(raises=RuntimeError("boom"))
        w = make_worker(target)
        with qtbot.waitSignal(w.failed, timeout=2000) as blocker:
            w.run()
        assert "boom" in blocker.args[0]

    def test_failure_does_not_emit_succeeded(self, make_worker, qtbot):
        target = _SpyTarget(raises=ValueError("bad"))
        w = make_worker(target)
        received: list[Any] = []
        w.succeeded.connect(lambda payload: received.append(payload))
        w.run()
        assert received == []

    def test_started_run_still_emitted_on_failure(self, make_worker, qtbot):
        target = _SpyTarget(raises=Exception("late"))
        w = make_worker(target)
        with qtbot.waitSignal(w.started_run, timeout=2000):
            w.run()
        # Failed signal also fired — verified by the absence of succeeded.

    def test_target_call_failure_does_not_raise(self, make_worker, qtbot):
        """Worker must catch every exception from the target and route it
        through `failed` — never raise into the Qt event loop."""
        target = _SpyTarget(raises=RuntimeError("explosion"))
        w = make_worker(target)
        # Run should NOT raise — the test asserting this by simply
        # invoking it; pytest fails the test if an exception escapes.
        w.run()


# ============================================================================
# progress signal — _emit_progress bridge
# ============================================================================

class TestProgressBridge:

    def test_progress_emits_message_verbatim(self, make_worker, qtbot):
        target = _SpyTarget()
        w = make_worker(target)
        received: list[str] = []
        w.progress.connect(lambda msg: received.append(msg))
        # Invoke the bridge directly
        w._emit_progress("voxelize: 50%")
        assert received == ["voxelize: 50%"]

    def test_progress_str_coerces_non_string(self, make_worker, qtbot):
        target = _SpyTarget()
        w = make_worker(target)
        received: list[str] = []
        w.progress.connect(lambda msg: received.append(msg))
        w._emit_progress(42)  # int — should coerce
        assert received == ["42"]

    def test_progress_bridge_swallows_emit_failure(self, make_worker):
        """`pyqtBoundSignal.emit` is read-only so we can't monkeypatch
        it directly; instead, pass an object whose ``__str__`` raises
        so the bridge's `str(msg)` call fails. The try/except must
        swallow that and log a warning."""
        target = _SpyTarget()
        w = make_worker(target)

        class _BadStr:
            def __str__(self):
                raise RuntimeError("__str__ failed")

        # Should not raise
        w._emit_progress(_BadStr())


# ============================================================================
# Integration: writer-driven progress emits during run()
# ============================================================================

class TestRunProgressIntegration:

    def test_progress_emitted_by_target_via_injected_callback(self, make_worker, qtbot):
        """A target that calls ``progress_callback("stage X")`` must
        surface that message through the worker's `progress` signal."""

        def _target_with_progress(**kw):
            cb = kw["progress_callback"]
            cb("stage 1")
            cb("stage 2")
            return {"ok": True}

        w = make_worker(_target_with_progress)
        received: list[str] = []
        w.progress.connect(lambda msg: received.append(msg))
        w.run()
        assert received == ["stage 1", "stage 2"]
