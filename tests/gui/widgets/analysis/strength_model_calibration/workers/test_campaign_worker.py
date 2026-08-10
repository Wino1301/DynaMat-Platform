"""Tests for workers.campaign_worker — the sequential seed-campaign loop.

``_run_campaign`` is invoked synchronously with the training pipeline
and the export gate stubbed at their source modules, pinning the
campaign's contracts:

- seeds are the sequential run ``start, start+1, ...`` with
  ``root_seed`` holding the start on every member;
- one member's failure (training or export) is contained — recorded
  as a report row while the loop continues;
- a stop lands as ``stopped_early`` and keeps everything already
  exported;
- ``last_result`` / ``last_destination`` name the last *exported*
  member, never a failed one.

Needs torch (the worker probes the device before looping) — skipped
where torch is absent, mirroring test_training_worker.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from dynamat.gui.widgets.analysis.strength_model_calibration.state import (  # noqa: E402
    campaign as campaign_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (  # noqa: E402
    CalibrationState,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.workers import (  # noqa: E402
    training_worker as tw_mod,
)
from dynamat.gui.widgets.analysis.strength_model_calibration.workers.campaign_worker import (  # noqa: E402
    CampaignWorker,
)
from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402

_SUMMARY = {"surface_gate_passed": 1.0, "RMSE_median": 50.0}


def _result(output_dir, stopped=False):
    return {
        "training_result": "TR",
        "assessment": {"summary": dict(_SUMMARY)},
        "uncertainty": {"standard_errors": {}},
        "output_dir": output_dir,
        "derived_stage": "best_clean",
        "stopped_early": stopped,
    }


@pytest.fixture
def state():
    s = CalibrationState()
    s.dataset = SimpleNamespace(tests=[], model=None)
    s.training_config = TrainingConfig(seed=42, root_seed=42)
    s.ensemble_enabled = True
    s.ensemble_size = 3
    s.calibration_config_form_data = {}
    return s


@pytest.fixture
def worker(qtbot, state):
    w = CampaignWorker(state=state, ontology_manager="OM")
    yield w


@pytest.fixture
def stubs(monkeypatch, tmp_path):
    """Stub the pipeline + export gate; record every member config."""
    rec = SimpleNamespace(configs=[], exports=[], fail_train=set(),
                          block_export=set(), stop_on=None)

    def _run_single(dataset, cfg, output_dir, device, stop_event,
                    on_csv_path=None):
        rec.configs.append(cfg)
        if on_csv_path is not None:
            on_csv_path(Path(output_dir) / "logs" / "epoch_metrics.csv")
        if cfg.seed in rec.fail_train:
            raise RuntimeError(f"diverged at seed {cfg.seed}")
        return _result(Path(output_dir), stopped=cfg.seed == rec.stop_on)

    def _export(member_state, om, created_by=None):
        seed = member_state.training_config.seed
        if seed in rec.block_export:
            raise campaign_mod.CampaignExportBlocked(
                [f"SHACL: bad card for {seed}"]
            )
        dest = tmp_path / f"JCPINN_SS316_{seed:03d}"
        rec.exports.append((seed, member_state))
        return dest

    monkeypatch.setattr(tw_mod, "run_single_calibration", _run_single)
    monkeypatch.setattr(campaign_mod, "export_campaign_member", _export)
    return rec


class TestCampaignLoop:

    def test_sequential_seeds_with_shared_root(self, worker, stubs):
        payload = worker._run_campaign()
        assert [c.seed for c in stubs.configs] == [42, 43, 44]
        assert all(c.root_seed == 42 for c in stubs.configs)
        assert [r["status"] for r in payload["report"]] == ["exported"] * 3
        assert payload["stopped_early"] is False

    def test_last_result_names_the_last_exported_member(self, worker, stubs):
        payload = worker._run_campaign()
        assert payload["last_destination"].endswith("JCPINN_SS316_044")
        assert payload["last_result"]["training_result"] == "TR"

    def test_report_rows_quote_the_gate(self, worker, stubs):
        payload = worker._run_campaign()
        assert all(
            r["surface_gate_passed"] == 1.0 for r in payload["report"]
        )

    def test_member_states_are_clones_not_the_live_state(
        self, worker, state, stubs,
    ):
        worker._run_campaign()
        for _seed, member_state in stubs.exports:
            assert member_state is not state
            assert member_state.exported_file_path is None
            assert member_state.parent_checkpoint_path is None
        # The live state is untouched by the loop.
        assert state.training_result is None
        assert state.output_dir is None

    def test_member_state_records_the_derived_snapshot(self, worker, stubs):
        worker._run_campaign()
        _seed, member_state = stubs.exports[0]
        form = member_state.calibration_config_form_data
        assert any(
            k.endswith("hasExportSnapshot") and v == "best_clean"
            for k, v in form.items()
        )


class TestFailureContainment:

    def test_train_failure_is_recorded_and_loop_continues(
        self, worker, stubs,
    ):
        stubs.fail_train = {43}
        payload = worker._run_campaign()
        statuses = {r["seed"]: r["status"] for r in payload["report"]}
        assert statuses == {
            42: "exported", 43: "train_failed", 44: "exported",
        }
        assert "diverged at seed 43" in [
            r for r in payload["report"] if r["seed"] == 43
        ][0]["detail"]

    def test_blocked_export_is_recorded_and_loop_continues(
        self, worker, stubs,
    ):
        stubs.block_export = {43}
        payload = worker._run_campaign()
        statuses = {r["seed"]: r["status"] for r in payload["report"]}
        assert statuses == {
            42: "exported", 43: "export_blocked", 44: "exported",
        }
        # The failed member never becomes "last": 44 does.
        assert payload["last_destination"].endswith("044")

    def test_all_failed_leaves_no_last_result(self, worker, stubs):
        stubs.fail_train = {42, 43, 44}
        payload = worker._run_campaign()
        assert payload["last_result"] is None
        assert payload["last_destination"] is None


class TestStop:

    def test_mid_training_stop_keeps_prior_exports(self, worker, stubs):
        stubs.stop_on = 43
        payload = worker._run_campaign()
        statuses = [r["status"] for r in payload["report"]]
        assert statuses == ["exported", "stopped"]
        assert payload["stopped_early"] is True
        assert payload["last_destination"].endswith("042")

    def test_stop_between_members(self, worker, stubs, monkeypatch):
        """A stop set while member 1 settles skips every later member."""
        original = campaign_mod.export_campaign_member

        def _export_then_stop(member_state, om, created_by=None):
            dest = original(member_state, om, created_by=created_by)
            worker.stop_requested.set()
            return dest

        monkeypatch.setattr(
            campaign_mod, "export_campaign_member", _export_then_stop,
        )
        payload = worker._run_campaign()
        assert len(payload["report"]) == 1
        assert payload["stopped_early"] is True
