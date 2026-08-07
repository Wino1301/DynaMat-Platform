"""Unit tests for dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker.

``TrainingWorker`` is a :class:`QThread` that wraps PINNTrainer
(single seed) or EnsembleRunner (multi-seed). Tests invoke
``run()`` synchronously and patch the heavy training backend so no
real model trains.

Validates that:
- Construction wires every documented attribute (dataset,
  training_config, output_dir as Path, ensemble_enabled,
  ensemble_size, _om).
- ``stop_requested`` is initialised to a fresh
  ``threading.Event`` (not the global default + not shared
  across instances).
- ``active_csv_path`` starts ``None``.
- The three documented signals (``seed_started``,
  ``finished_ok``, ``finished_error``) are exposed.
- ``run()`` failure path (any exception, including
  ``ImportError``) is caught, formatted as a traceback, and
  emitted via ``finished_error``. The worker never raises into
  the Qt event loop.
- Single-seed run emits ``seed_started(1, 1)`` exactly once.
- Single-seed happy path emits ``finished_ok`` with a dict
  carrying the five documented keys (``training_result``,
  ``assessment``, ``uncertainty``, ``output_dir``,
  ``stopped_early``).
- ``stopped_early`` flag mirrors the ``stop_requested`` event
  state when it is set during the run.
- Ensemble path constructs the runner with the documented
  callbacks.
"""

from __future__ import annotations

import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.workers import (  # noqa: E402
    training_worker as tw,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.workers.training_worker import (
    TrainingWorker,
)


# ============================================================================
# Torch availability — the worker's run() imports torch at the top of its
# try block, so every run()-driven test fundamentally needs torch to be
# installed.  Construction-only tests don't.  CI environments without
# torch (the cloud test runner does not bundle it today) should skip the
# torch-dependent classes rather than fail loudly.
# ============================================================================

try:
    import torch  # noqa: F401
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

torch_required = pytest.mark.skipif(
    not _HAS_TORCH,
    reason="TrainingWorker.run() imports torch; not available in this environment",
)


# ============================================================================
# Stub trainer + assessor + uncertainty + surface generator
# ============================================================================

class _StubLogger:
    def __init__(self, logs_dir: Path):
        self.logs_dir = logs_dir


class _StubTrainer:
    """Replaces PINNTrainer — captures construction args, returns a fixed result."""

    from_checkpoint_calls: list = []

    def __init__(self, dataset, config, output_dir, device, stop_event=None,
                 model=None):
        self.dataset = dataset
        self.cfg = config
        self.config = config
        self.output_dir = output_dir
        self.device = device
        self.stop_event = stop_event
        self.model = model
        # The worker reads logger.logs_dir to compute active_csv_path
        self.logger = _StubLogger(Path(output_dir) / "logs")

    def train(self):
        return SimpleNamespace(
            network=SimpleNamespace(),
            parameter_layer=SimpleNamespace(),
            jc_params={"A": 350.0},
        )

    @classmethod
    def from_checkpoint(cls, checkpoint_path, dataset, *, output_dir=None,
                        device="cpu", stop_event=None, model=None):
        # ``output_dir`` landed on the real signature in 17cc9ad8 (a
        # continued run no longer eats its parent's logs); the stub
        # tracks it so the dispatch tests exercise the call the worker
        # actually makes.
        cls.from_checkpoint_calls.append({
            "checkpoint_path": checkpoint_path,
            "dataset": dataset,
            "output_dir": output_dir,
            "device": device,
            "stop_event": stop_event,
            "model": model,
        })
        cfg = SimpleNamespace(max_epochs=999, sigmoid_corridor=None)
        instance = cls(dataset, cfg,
                       output_dir or Path(checkpoint_path).parent,
                       device, stop_event, model=model)
        return instance


class _StubAssessor:
    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def assess(self):
        return SimpleNamespace(score=0.95)


class _StubHessian:
    def __init__(self, *args, **kwargs):
        pass

    def compute(self, *args, **kwargs):
        return SimpleNamespace(standard_errors={"A": 5.0})


class _StubSurfaceGenerator:
    def __init__(self, *args, **kwargs):
        pass

    def generate_all(self, **kwargs):
        return None


class _StubEnsembleConfig:
    def __init__(self, n_seeds, training_config):
        self.n_seeds = n_seeds
        self.training_config = training_config


class _StubEnsembleRunner:
    """Captures construction args, returns a fixed ensemble result."""

    instances: list["_StubEnsembleRunner"] = []

    def __init__(self, dataset, config, output_dir, ontology_manager=None,
                 device=None, stop_event=None, on_seed_start=None,
                 calibration_config=None,
                 parent_card_uri=None, parent_activity_uri=None,
                 created_by=None):
        self.dataset = dataset
        self.config = config
        self.output_dir = output_dir
        self.ontology_manager = ontology_manager
        self.device = device
        self.stop_event = stop_event
        self.on_seed_start = on_seed_start
        self.calibration_config = calibration_config
        self.parent_card_uri = parent_card_uri
        self.parent_activity_uri = parent_activity_uri
        self.created_by = created_by
        _StubEnsembleRunner.instances.append(self)

    def run(self):
        # Trigger the seed_start callback once to verify wiring
        if self.on_seed_start:
            self.on_seed_start(1, self.config.n_seeds, Path("/tmp/seed1.csv"))
        return SimpleNamespace(consensus_params={"A": 350.0})


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def reset_ensemble_stub():
    _StubEnsembleRunner.instances.clear()
    yield
    _StubEnsembleRunner.instances.clear()


@pytest.fixture
def patch_single_seed_stack(monkeypatch):
    """Install single-seed stubs in the PINN facade."""
    import dynamat.models.calibration.pinn as jcp
    monkeypatch.setattr(jcp, "PINNTrainer", _StubTrainer, raising=False)
    monkeypatch.setattr(jcp, "ModelAssessor", _StubAssessor, raising=False)
    monkeypatch.setattr(jcp, "HessianUncertainty", _StubHessian, raising=False)
    monkeypatch.setattr(jcp, "SurfaceGenerator", _StubSurfaceGenerator, raising=False)


@pytest.fixture
def patch_ensemble_stack(monkeypatch):
    import dynamat.models.calibration.pinn as jcp
    monkeypatch.setattr(jcp, "EnsembleConfig", _StubEnsembleConfig, raising=False)
    monkeypatch.setattr(jcp, "EnsembleRunner", _StubEnsembleRunner, raising=False)


@pytest.fixture
def fake_dataset():
    """Minimal dataset with one test — enough for the assessor + hessian path."""
    import numpy as np
    test = SimpleNamespace(
        strain=np.array([0.01, 0.02, 0.03]),
        strain_rate=np.array([1000.0, 1000.0, 1000.0]),
        T_star=np.array([0.0, 0.0, 0.0]),
        stress=np.array([100.0, 200.0, 300.0]),
        w_point=np.array([1.0, 1.0, 1.0]),
    )
    from dynamat.models.constitutive import JOHNSON_COOK
    return SimpleNamespace(
        tests=[test], elastic_modulus=200_000.0, model=JOHNSON_COOK,
    )


@pytest.fixture
def worker(qtbot, tmp_path, fake_dataset):
    config = SimpleNamespace(sigmoid_corridor=None)
    w = TrainingWorker(
        dataset=fake_dataset,
        training_config=config,
        output_dir=tmp_path / "out",
        ensemble_enabled=False,
        ensemble_size=5,
        ontology_manager="OM_SENTINEL",
    )
    yield w
    if w.isRunning():
        w.quit()
        w.wait()


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_attrs_wired(self, worker, fake_dataset, tmp_path):
        assert worker.dataset is fake_dataset
        assert worker.output_dir == tmp_path / "out"
        assert isinstance(worker.output_dir, Path)
        assert worker.ensemble_enabled is False
        assert worker.ensemble_size == 5
        assert worker._om == "OM_SENTINEL"

    def test_output_dir_coerced_to_path(self, qtbot, fake_dataset):
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(),
            output_dir="/tmp/string_path",  # plain str
        )
        try:
            assert isinstance(w.output_dir, Path)
            assert w.output_dir == Path("/tmp/string_path")
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_stop_requested_is_fresh_event(self, worker):
        assert isinstance(worker.stop_requested, threading.Event)
        assert worker.stop_requested.is_set() is False

    def test_stop_events_independent_per_instance(self, qtbot, fake_dataset, tmp_path):
        w1 = TrainingWorker(
            dataset=fake_dataset, training_config=SimpleNamespace(),
            output_dir=tmp_path,
        )
        w2 = TrainingWorker(
            dataset=fake_dataset, training_config=SimpleNamespace(),
            output_dir=tmp_path,
        )
        try:
            w1.stop_requested.set()
            assert w2.stop_requested.is_set() is False
        finally:
            for w in (w1, w2):
                if w.isRunning():
                    w.quit()
                    w.wait()

    def test_active_csv_path_starts_none(self, worker):
        assert worker.active_csv_path is None

    def test_signals_exposed(self, worker):
        assert hasattr(worker, "seed_started")
        assert hasattr(worker, "finished_ok")
        assert hasattr(worker, "finished_error")


# ============================================================================
# run() — single seed happy path
# ============================================================================

@torch_required
class TestRunSingleSeed:

    def test_finished_ok_dict_has_documented_keys(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()
        result = blocker.args[0]
        assert isinstance(result, dict)
        assert set(result.keys()) >= {
            "training_result", "assessment", "uncertainty",
            "output_dir", "stopped_early",
        }

    def test_assessment_and_uncertainty_populated(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()
        result = blocker.args[0]
        assert result["assessment"] is not None
        assert result["uncertainty"] is not None

    def test_seed_started_emitted_once_for_single(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        received: list[tuple] = []
        worker.seed_started.connect(lambda i, n: received.append((i, n)))
        worker.run()
        assert received == [(1, 1)]

    def test_active_csv_path_set_during_run(
        self, worker, patch_single_seed_stack, qtbot, tmp_path,
    ):
        worker.run()
        assert worker.active_csv_path is not None
        assert worker.active_csv_path.name == "epoch_metrics.csv"


# ============================================================================
# stopped_early flag
# ============================================================================

@torch_required
class TestStoppedEarly:

    def test_stopped_flag_set_when_event_set(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        # Pre-set the stop event so the post-train check fires.
        worker.stop_requested.set()
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()
        result = blocker.args[0]
        assert result["stopped_early"] is True

    def test_stopped_flag_false_when_event_not_set(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()
        assert blocker.args[0]["stopped_early"] is False


# ============================================================================
# SimplifiedFit (scipy NLLS) dispatch — torch-free path
# ============================================================================

class TestSimplifiedFitDispatch:
    """When training_config is a JCFitConfig, run() routes to the scipy
    fit and returns the same result-dict contract the PINN paths emit —
    without importing torch.
    """

    @pytest.fixture
    def patch_jc_fit_stack(self, monkeypatch):
        import dynamat.models.calibration.fit as jcf

        def _fake_fit(dataset, config, model=None):
            return SimpleNamespace(
                params={"A": 350.0, "B": 600.0, "n": 0.3, "C": 0.02, "m": 1.0},
            )

        def _fake_unc(fit_result):
            import numpy as np
            return SimpleNamespace(
                standard_errors={"A": 1.0, "B": 2.0, "n": 0.01, "C": 0.001, "m": 0.05},
                covariance_matrix=np.eye(5),
                correlation_matrix=np.eye(5),
                residual_variance=12.3,
                identifiability_flags={
                    n: "identified" for n in ("A", "B", "n", "C", "m")
                },
                identifiability_flag_m="identified",
            )

        def _fake_assess(params, dataset):
            return SimpleNamespace(
                per_test=[{"test_id": "T1", "RMSE": 10.0}],
                summary={"RMSE_median": 10.0, "n_tests": 1},
                dqv_metrics=[{"metric_uri": "dyn:RMSEMetric", "value": 10.0}],
            )

        calls: dict = {}

        def _fake_write(result, params, dataset, output_dir):
            calls["write"] = (params, output_dir)

        monkeypatch.setattr(jcf, "fit_parameters", _fake_fit, raising=False)
        monkeypatch.setattr(jcf, "compute_uncertainty", _fake_unc, raising=False)
        monkeypatch.setattr(jcf, "assess_fit", _fake_assess, raising=False)
        monkeypatch.setattr(jcf, "write_assessment_csvs", _fake_write, raising=False)
        return calls

    @pytest.fixture
    def simplified_worker(self, qtbot, tmp_path, fake_dataset):
        from dynamat.models.calibration.fit.core.fit import JCFitConfig
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=JCFitConfig(method="trf"),
            output_dir=tmp_path / "out",
        )
        yield w
        if w.isRunning():
            w.quit()
            w.wait()

    def test_returns_contract_dict(self, simplified_worker, patch_jc_fit_stack, qtbot):
        with qtbot.waitSignal(simplified_worker.finished_ok, timeout=2000) as blocker:
            simplified_worker.run()
        result = blocker.args[0]
        assert set(result.keys()) >= {
            "training_result", "assessment", "uncertainty",
            "output_dir", "stopped_early",
        }
        # training_result carries .params (read by state.get_params).
        assert result["training_result"].params["A"] == 350.0
        # uncertainty + assessment are Fit-shaped dicts the writer reads.
        assert result["uncertainty"]["identifiability_flag_m"] == "identified"
        assert result["assessment"]["dqv_metrics"][0]["metric_uri"] == "dyn:RMSEMetric"
        assert result["stopped_early"] is False

    def test_emits_seed_started_once(self, simplified_worker, patch_jc_fit_stack):
        received: list[tuple] = []
        simplified_worker.seed_started.connect(lambda i, n: received.append((i, n)))
        simplified_worker.run()
        assert received == [(1, 1)]

    def test_assessment_csvs_written_to_output_dir(
        self, simplified_worker, patch_jc_fit_stack,
    ):
        simplified_worker.run()
        params, output_dir = patch_jc_fit_stack["write"]
        assert output_dir == simplified_worker.output_dir
        assert params["A"] == 350.0


# ============================================================================
# run() — failure path
# ============================================================================

@torch_required
class TestRunFailure:

    def test_exception_emits_finished_error(self, qtbot, tmp_path, fake_dataset, monkeypatch):
        # Patch PINNTrainer to raise immediately
        import dynamat.models.calibration.pinn as jcp

        class _RaisingTrainer:
            def __init__(self, *a, **kw):
                raise RuntimeError("boom")

        monkeypatch.setattr(jcp, "PINNTrainer", _RaisingTrainer, raising=False)
        monkeypatch.setattr(jcp, "ModelAssessor", _StubAssessor, raising=False)
        monkeypatch.setattr(jcp, "HessianUncertainty", _StubHessian, raising=False)
        monkeypatch.setattr(jcp, "SurfaceGenerator", _StubSurfaceGenerator, raising=False)

        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(),
            output_dir=tmp_path,
        )
        try:
            with qtbot.waitSignal(w.finished_error, timeout=2000) as blocker:
                w.run()
            trace = blocker.args[0]
            assert "RuntimeError" in trace
            assert "boom" in trace
        finally:
            if w.isRunning():
                w.quit()
                w.wait()


# ============================================================================
# Ensemble path
# ============================================================================

@torch_required
class TestRunEnsemble:

    def test_ensemble_runner_constructed_with_kwargs(
        self, qtbot, tmp_path, fake_dataset, patch_ensemble_stack,
    ):
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(),
            output_dir=tmp_path,
            ensemble_enabled=True,
            ensemble_size=3,
            ontology_manager="OM_SENTINEL",
        )
        try:
            with qtbot.waitSignal(w.finished_ok, timeout=2000):
                w.run()
            assert len(_StubEnsembleRunner.instances) == 1
            runner = _StubEnsembleRunner.instances[0]
            assert runner.config.n_seeds == 3
            assert runner.ontology_manager == "OM_SENTINEL"
            assert runner.stop_event is w.stop_requested
            assert runner.on_seed_start is not None
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_ensemble_emits_seed_started(
        self, qtbot, tmp_path, fake_dataset, patch_ensemble_stack,
    ):
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(),
            output_dir=tmp_path,
            ensemble_enabled=True,
            ensemble_size=3,
        )
        try:
            received: list[tuple] = []
            w.seed_started.connect(lambda i, n: received.append((i, n)))
            w.run()
            # The stub triggers the callback once for seed 1
            assert received == [(1, 3)]
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_ensemble_finished_ok_assessment_and_uncertainty_none(
        self, qtbot, tmp_path, fake_dataset, patch_ensemble_stack,
    ):
        # Ensemble runner aggregates internally — worker forwards None
        # for assessment + uncertainty.
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(),
            output_dir=tmp_path,
            ensemble_enabled=True,
            ensemble_size=2,
        )
        try:
            with qtbot.waitSignal(w.finished_ok, timeout=2000) as blocker:
                w.run()
            result = blocker.args[0]
            assert result["assessment"] is None
            assert result["uncertainty"] is None
        finally:
            if w.isRunning():
                w.quit()
                w.wait()


# ============================================================================
# _run_continued (warm-start)
# ============================================================================

@pytest.fixture
def reset_from_checkpoint_log():
    _StubTrainer.from_checkpoint_calls.clear()
    yield
    _StubTrainer.from_checkpoint_calls.clear()


@torch_required
class TestRunContinued:

    def test_parent_checkpoint_path_dispatches_to_from_checkpoint(
        self, qtbot, tmp_path, fake_dataset,
        patch_single_seed_stack, reset_from_checkpoint_log,
    ):
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(max_epochs=2000, sigmoid_corridor=None),
            output_dir=tmp_path / "out",
            parent_checkpoint_path=ckpt,
        )
        try:
            with qtbot.waitSignal(w.finished_ok, timeout=3000):
                w.run()
            assert len(_StubTrainer.from_checkpoint_calls) == 1
            call = _StubTrainer.from_checkpoint_calls[0]
            assert call["checkpoint_path"] == ckpt
            assert call["dataset"] is fake_dataset
            assert call["stop_event"] is w.stop_requested
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_no_parent_checkpoint_path_no_from_checkpoint_call(
        self, qtbot, tmp_path, fake_dataset,
        patch_single_seed_stack, reset_from_checkpoint_log,
    ):
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(max_epochs=2000, sigmoid_corridor=None),
            output_dir=tmp_path / "out",
        )
        try:
            with qtbot.waitSignal(w.finished_ok, timeout=3000):
                w.run()
            assert _StubTrainer.from_checkpoint_calls == []
        finally:
            if w.isRunning():
                w.quit()
                w.wait()

    def test_continued_overrides_max_epochs_from_form(
        self, qtbot, tmp_path, fake_dataset,
        patch_single_seed_stack, reset_from_checkpoint_log,
    ):
        # User bumped max_epochs on Page 3; worker must overlay it onto
        # the trainer's cfg (which from_checkpoint restored from the
        # parent's checkpoint).
        ckpt = tmp_path / "checkpoint_final.pt"
        ckpt.write_bytes(b"stub")
        w = TrainingWorker(
            dataset=fake_dataset,
            training_config=SimpleNamespace(max_epochs=5000, sigmoid_corridor=None),
            output_dir=tmp_path / "out",
            parent_checkpoint_path=ckpt,
        )
        try:
            # Inject a verifier that captures the trainer's cfg.max_epochs
            # right before train() runs.
            seen: dict = {}
            real_run_continued = w._run_continued
            def wrapped(device):
                result = real_run_continued(device)
                return result
            # Hook into _StubTrainer's train method to capture cfg.
            original_train = _StubTrainer.train
            def capturing_train(self):
                seen["max_epochs"] = self.cfg.max_epochs
                return original_train(self)
            _StubTrainer.train = capturing_train
            try:
                with qtbot.waitSignal(w.finished_ok, timeout=3000):
                    w.run()
                assert seen.get("max_epochs") == 5000
            finally:
                _StubTrainer.train = original_train
        finally:
            if w.isRunning():
                w.quit()
                w.wait()


# ============================================================================
# _resolve_deliverable / _adopt_deliverable — one network per run folder
# ============================================================================

class TestResolveDeliverable:
    """A finished run's artifacts must all describe the same network.

    ``PINNTrainer.train`` returns its *live* state, which is the last
    epoch, but the run's deliverable is the ``best_clean`` latch — the
    phase-3 sweet spot.  Resolving that once and feeding the assessor,
    the Hessian, and the surface generator from it is what stops a run
    folder ending up half ``best_clean`` and half ``final``: metrics
    describing one epoch beside surfaces describing another, with
    ``dyn:hasExportSnapshot`` claiming a third thing.
    """

    def _result(self):
        return SimpleNamespace(
            network="LIVE_NET", parameter_layer="LIVE_LAYER",
            jc_params={"A": 1.0}, sigmoid_values={"A": 0.1},
        )

    def _patch_loader(self, monkeypatch, epoch=7092):
        """Make load_constitutive_model return marker objects."""
        import dynamat.models.calibration.pinn.forward.checkpoint as ckpt_mod
        monkeypatch.setattr(
            ckpt_mod, "load_constitutive_model",
            lambda path, **kw: ("STAGE_NET", "STAGE_LAYER"),
        )
        import torch
        monkeypatch.setattr(
            torch, "load", lambda *a, **kw: {"epoch": epoch},
        )

    def test_prefers_best_clean(self, tmp_path, monkeypatch, fake_dataset):
        for stage in ("final", "best_clean"):
            (tmp_path / f"checkpoint_{stage}.pt").write_bytes(b"")
        self._patch_loader(monkeypatch)
        net, layer, stage, epoch = tw._resolve_deliverable(
            self._result(), fake_dataset, tmp_path, "cpu",
        )
        assert (net, layer, stage, epoch) == (
            "STAGE_NET", "STAGE_LAYER", "best_clean", 7092,
        )

    def test_falls_back_to_final(self, tmp_path, monkeypatch, fake_dataset):
        """The latch is optional and never fires on a stopped-early run."""
        (tmp_path / "checkpoint_final.pt").write_bytes(b"")
        self._patch_loader(monkeypatch, epoch=19999)
        _net, _layer, stage, epoch = tw._resolve_deliverable(
            self._result(), fake_dataset, tmp_path, "cpu",
        )
        assert stage == "final"
        assert epoch == 19999

    def test_no_checkpoints_keeps_the_in_memory_network(
        self, tmp_path, fake_dataset,
    ):
        """A run whose checkpoints failed to write is still assessable."""
        result = self._result()
        net, layer, stage, epoch = tw._resolve_deliverable(
            result, fake_dataset, tmp_path, "cpu",
        )
        assert (net, layer) == ("LIVE_NET", "LIVE_LAYER")
        assert stage is None and epoch is None

    def test_unloadable_stage_falls_through(
        self, tmp_path, monkeypatch, fake_dataset,
    ):
        """A corrupt best_clean must not cost the run its assessment."""
        for stage in ("final", "best_clean"):
            (tmp_path / f"checkpoint_{stage}.pt").write_bytes(b"")

        calls = []

        def _load(path, **kw):
            calls.append(str(path))
            if "best_clean" in str(path):
                raise RuntimeError("corrupt payload")
            return ("FINAL_NET", "FINAL_LAYER")

        import dynamat.models.calibration.pinn.forward.checkpoint as ckpt_mod
        monkeypatch.setattr(ckpt_mod, "load_constitutive_model", _load)
        import torch
        monkeypatch.setattr(torch, "load", lambda *a, **kw: {"epoch": 5})

        _net, _layer, stage, _epoch = tw._resolve_deliverable(
            self._result(), fake_dataset, tmp_path, "cpu",
        )
        assert stage == "final"
        assert len(calls) == 2

    def test_adopt_repoints_the_result(self):
        """The parameter card must describe the deliverable, not the last epoch."""
        result = self._result()
        layer = SimpleNamespace(
            get_params=lambda: {"A": 2.0},
            get_sigmoid_values=lambda: {"A": 0.9},
        )
        tw._adopt_deliverable(result, "STAGE_NET", layer)
        assert result.network == "STAGE_NET"
        assert result.parameter_layer is layer
        assert result.jc_params == {"A": 2.0}
        assert result.sigmoid_values == {"A": 0.9}

    def test_adopt_tolerates_a_layer_without_accessors(self):
        """Swapping the models is the load-bearing part."""
        result = self._result()
        tw._adopt_deliverable(result, "STAGE_NET", SimpleNamespace())
        assert result.network == "STAGE_NET"
        assert result.jc_params == {"A": 1.0}   # left as-is

    def test_worker_reports_the_derived_stage(
        self, worker, patch_single_seed_stack, qtbot,
    ):
        """The Export page reads this to stop assuming 'final'."""
        with qtbot.waitSignal(worker.finished_ok, timeout=2000) as blocker:
            worker.run()
        assert "derived_stage" in blocker.args[0]
