"""Tests for ``tools/migrations/migrate_collocation_ratio_to_count.py``.

Pins that a run's ``dyn:hasCollocationRatio`` becomes the point count the run
drew, in its activity TTL (one line, every other byte kept) and in its
``checkpoint_final.pt`` (everything but the config kept), that the migrated
run loads into today's ``TrainingConfig``, that the dry run writes nothing,
and that a run whose count cannot be established is reported and left alone.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "tools" / "migrations" / "migrate_collocation_ratio_to_count.py"
)

_TTL = """@prefix dyn: <https://dynamat.utep.edu/ontology#> .
@prefix prov: <http://www.w3.org/ns/prov#> .

dyn:R_CalibActivity a dyn:JCCalibrationActivity ;
    prov:used dyn:S_0001_SHPBTest,
        dyn:S_0002_SHPBTest,
        dyn:S_0003_SHPBTest ;
    dyn:hasHyperparameterConfig [ a dyn:PINNHyperparameterConfig ;
            dyn:hasCollocationEarlyStrain 1.5e-01 ;
            dyn:hasCollocationRatio 8e-01 ;
            dyn:hasOffTrajectoryNPoints 25000 ] .
"""


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("migrate_collocation_ratio_to_count", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # dataclasses resolve annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop(spec.name, None)


def _old_config(**extra) -> dict:
    """A config dict as a checkpoint stored it before the change."""
    return {"max_epochs": 5000, "collocation_ratio": 0.8, "off_trajectory_n_points": 25000, **extra}


def _write_run(root: Path, *, lengths=(1000, 1000, 1000), config: dict | None = None) -> Path:
    """A run folder; the fourth test of its card was excluded from training."""
    run = root / "SS" / "single_seed" / "R"
    run.mkdir(parents=True)
    # CRLF on purpose: the edit must keep a file's line endings.
    (run / "R_calibration_activity.ttl").write_bytes(_TTL.replace("\n", "\r\n").encode())
    manifest = [
        {"test_uri": f"https://dynamat.utep.edu/ontology#S_000{i}_SHPBTest", "included": True, "n_points": n}
        for i, n in enumerate(lengths, start=1)
    ] + [{"test_uri": "https://dynamat.utep.edu/ontology#S_0009_SHPBTest", "included": False, "n_points": 1000}]
    (run / "R_training_card.json").write_text(json.dumps({"test_manifest": manifest}), encoding="utf-8")
    torch.save({
        "network_state": {"w": torch.arange(6.0).reshape(2, 3)},
        "numpy_rng": np.random.RandomState(3).get_state(),
        "history": [{"L_data": 1.5, "L_phys": float("nan")}],
        "config": _old_config() if config is None else config,
    }, run / "R_checkpoint_final.pt")
    return run


def _load(run: Path) -> dict:
    return torch.load(run / "R_checkpoint_final.pt", map_location="cpu", weights_only=False)


def _files(run: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in run.iterdir()}


def test_dry_run_reports_the_count_and_writes_nothing(mig, tmp_path):
    run = _write_run(tmp_path)
    before = _files(run)

    scanned, [result] = mig.run([tmp_path], apply=False)

    assert scanned == 1
    assert (result.ratio, result.n_tests, result.count) == (0.8, 3, 2400)
    assert result.problems == []
    assert not result.written
    assert _files(run) == before


def test_apply_changes_one_line_of_the_ttl(mig, tmp_path):
    run = _write_run(tmp_path)
    old = (run / "R_calibration_activity.ttl").read_bytes()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.written
    assert (run / "R_calibration_activity.ttl").read_bytes() == old.replace(
        b"dyn:hasCollocationRatio 8e-01 ;", b"dyn:hasOnTrajectoryNPoints 2400 ;"
    )
    # Idempotent, and no temporary file left behind.
    assert mig.run([tmp_path], apply=True) == (1, [])
    assert len(_files(run)) == 3


def test_apply_changes_only_the_checkpoint_config(mig, tmp_path):
    run = _write_run(tmp_path, config=_old_config(lambda_temp_flat=0.0, temp_freeze_epochs=0))
    old = _load(run)

    mig.run([tmp_path], apply=True)

    new = _load(run)
    cfg = new.pop("config")
    old.pop("config")
    assert mig.same(new, old)
    assert cfg == {"max_epochs": 5000, "on_trajectory_n_points": 2400, "off_trajectory_n_points": 25000}
    # What "Continue" does with it.
    assert TrainingConfig(**cfg).on_trajectory_n_points == 2400


def test_ensemble_without_a_checkpoint_is_migrated(mig, tmp_path):
    run = _write_run(tmp_path)
    (run / "R_checkpoint_final.pt").unlink()

    _, [result] = mig.run([tmp_path], apply=True)

    assert result.written and result.checkpoint is None
    assert b"hasOnTrajectoryNPoints 2400" in (run / "R_calibration_activity.ttl").read_bytes()


@pytest.mark.parametrize("kwargs, message", [
    ({"lengths": (1000, 1000)}, "are not the activity's"),
    ({"lengths": (1000, 1000, 2000)}, "record lengths differ"),
    ({"config": _old_config(collocation_ratio=1.0)}, "is not the TTL's"),
    ({"config": _old_config(lambda_temp_flat=0.3)}, "was active"),
])
def test_unclear_run_is_reported_and_left_alone(mig, tmp_path, capsys, kwargs, message):
    run = _write_run(tmp_path, **kwargs)
    before = _files(run)

    assert mig.main(["--apply", "--dir", str(tmp_path)]) == 1

    assert message in capsys.readouterr().out
    assert _files(run) == before
