"""Tests for dynamat.gui.widgets.analysis.shot_predictor.tasks."""

from __future__ import annotations

import threading

import pytest

from dynamat.gui.widgets.analysis.shot_predictor.tasks import TaskRunner


@pytest.fixture
def runner(qtbot):
    runner = TaskRunner()
    yield runner
    runner.shutdown()


def _idle(qtbot, runner) -> None:
    qtbot.waitUntil(lambda: not runner.is_busy, timeout=10_000)


def test_runs_in_order_off_the_gui_thread(qtbot, runner):
    done, threads, messages = [], [], []
    runner.busy.connect(messages.append)
    for name in ("a", "b"):
        runner.run(name, f"running {name}",
                   lambda _w, name=name: threads.append(threading.get_ident()) or name,
                   done.append)
    _idle(qtbot, runner)
    assert done == ["a", "b"]
    assert threading.get_ident() not in threads
    assert messages == ["running a", "running b", ""]


def test_a_newer_task_replaces_a_waiting_one_of_its_name(qtbot, runner):
    gate, done = threading.Event(), []
    runner.run("first", "", lambda _w: gate.wait(10), lambda _r: done.append("first"))
    for value in (1, 2, 3):
        runner.run("read", "", lambda _w, value=value: value, done.append)
    gate.set()
    _idle(qtbot, runner)
    assert done == ["first", 3]


def test_a_failure_is_reported_and_the_next_task_runs(qtbot, runner):
    errors, done = [], []
    runner.failed.connect(errors.append)

    def fail(_worker):
        raise ValueError("no such shot")

    runner.run("bad", "", fail, done.append)
    runner.run("good", "", lambda _w: "ok", done.append)
    _idle(qtbot, runner)
    assert [str(e) for e in errors] == ["no such shot"] and done == ["ok"]


def test_progress_and_stop(qtbot, runner):
    seen, done = [], []

    def count(worker):
        for i in range(1000):
            if worker.isInterruptionRequested():
                return i
            worker.progress.emit(i)
            worker.msleep(5)
        return None

    def on_progress(i):
        seen.append(i)
        if i == 3:
            runner.stop()

    runner.run("count", "", count, done.append, on_progress)
    _idle(qtbot, runner)
    assert seen[:4] == [0, 1, 2, 3] and done[0] is not None and done[0] < 1000


def test_shutdown_waits_and_drops_the_rest(qtbot, runner):
    ran = []
    runner.run("slow", "", lambda worker: worker.msleep(100) or ran.append("slow"),
               lambda _r: None)
    runner.run("next", "", lambda _w: ran.append("next"), lambda _r: None)
    runner.shutdown()
    assert ran == ["slow"]
    _idle(qtbot, runner)
    assert ran == ["slow"]
