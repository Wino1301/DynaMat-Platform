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
import time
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
from dynamat.gui.widgets.analysis.strength_model_calibration.workers import (  # noqa: E402
    campaign_worker as cw_mod,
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
    """Stub the pipeline + export gate; record every member config.

    The janitor is stubbed out too: it globs the *real* system temp
    directory, and a unit test must not reach outside ``tmp_path``.
    :class:`TestJanitor` exercises it directly against a fake temp root.
    """
    rec = SimpleNamespace(configs=[], exports=[], dirs=[], fail_train=set(),
                          block_export=set(), discard_seeds=set(),
                          discard_flags=[], stop_on=None, swept=0,
                          abort_flags=[], phase1_ratio={})

    def _run_single(dataset, cfg, output_dir, device, stop_event,
                    on_csv_path=None, abort_on_phase1_swap=False):
        rec.configs.append(cfg)
        rec.abort_flags.append(abort_on_phase1_swap)
        rec.dirs.append(Path(output_dir))
        # A real run leaves artefacts behind; an empty directory would
        # let a broken rmtree pass unnoticed.
        (Path(output_dir) / "checkpoint_final.pt").write_bytes(b"x" * 32)
        if on_csv_path is not None:
            on_csv_path(Path(output_dir) / "logs" / "epoch_metrics.csv")
        if cfg.seed in rec.fail_train:
            raise RuntimeError(f"diverged at seed {cfg.seed}")
        out = _result(Path(output_dir), stopped=cfg.seed == rec.stop_on)
        ratio = rec.phase1_ratio.get(cfg.seed)
        if ratio is not None:
            # Mirrors run_single_calibration: an armed, flagged member
            # comes back unassessed; otherwise the ratio is on the summary.
            out["phase1_thermal_ratio"] = ratio
            if abort_on_phase1_swap and ratio > 3.0:
                out.update(phase1_aborted=True, assessment=None,
                           uncertainty=None)
            else:
                out["assessment"]["summary"][
                    "surface_phase1_thermal_ratio"] = ratio
        return out

    def _export(member_state, om, created_by=None,
                discard_failing_gate=False):
        seed = member_state.training_config.seed
        rec.discard_flags.append(discard_failing_gate)
        if seed in rec.block_export:
            raise campaign_mod.CampaignExportBlocked(
                [f"SHACL: bad card for {seed}"]
            )
        if seed in rec.discard_seeds:
            # Mirrors the real refusal, prefix included — the worker
            # keys its status off that prefix.
            raise campaign_mod.CampaignExportBlocked(
                [f"surface gate: member failed for {seed}"]
            )
        dest = tmp_path / f"JCPINN_SS316_{seed:03d}"
        rec.exports.append((seed, member_state))
        return dest

    def _sweep(*_a, **_k):
        rec.swept += 1

    # Members stage under ``tmp_path`` rather than the real temp area:
    # the worker's ``mkdtemp`` is what these tests are about, and a
    # suite that exercises it must not leave its own trees on the
    # workstation it is checking for leftover trees.
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(
        cw_mod.tempfile, "gettempdir", lambda: str(staging),
    )
    monkeypatch.setattr(tw_mod, "run_single_calibration", _run_single)
    monkeypatch.setattr(campaign_mod, "export_campaign_member", _export)
    monkeypatch.setattr(cw_mod, "_sweep_stale_member_trees", _sweep)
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

    def test_report_rows_say_when_an_input_was_replaced(self, worker, stubs, monkeypatch):
        monkeypatch.setattr(cw_mod, "unkept_note", lambda folder: f"replaced in {folder.name}")
        payload = worker._run_campaign()
        assert [r["detail"] for r in payload["report"]] == [
            f"replaced in JCPINN_SS316_0{seed}" for seed in (42, 43, 44)]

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


class TestDiscardFailingMembers:
    """Page 3's "Discard Gate Failures" toggle, end to end in the loop."""

    def test_flag_is_forwarded_from_state(self, worker, state, stubs):
        state.discard_failing_members = True
        worker._run_campaign()
        assert stubs.discard_flags == [True, True, True]

    def test_default_forwards_false(self, worker, stubs):
        worker._run_campaign()
        assert stubs.discard_flags == [False, False, False]

    def test_discarded_member_gets_its_own_status(self, worker, state, stubs):
        """A working filter must not report as a broken export.

        At the measured ~10% pass rate this status is what nine rows in
        ten will carry, so conflating it with ``export_blocked`` would
        make a healthy campaign read as near-total failure.
        """
        state.discard_failing_members = True
        stubs.discard_seeds = {43}
        payload = worker._run_campaign()
        statuses = {r["seed"]: r["status"] for r in payload["report"]}
        assert statuses == {
            42: "exported", 43: "gate_discarded", 44: "exported",
        }

    def test_discard_and_block_stay_distinct_in_one_campaign(
        self, worker, state, stubs,
    ):
        state.discard_failing_members = True
        stubs.discard_seeds = {43}
        stubs.block_export = {44}
        payload = worker._run_campaign()
        statuses = {r["seed"]: r["status"] for r in payload["report"]}
        assert statuses == {
            42: "exported", 43: "gate_discarded", 44: "export_blocked",
        }

    def test_discarded_member_keeps_its_verdict_on_the_report(
        self, worker, state, stubs,
    ):
        """Artefacts are dropped; the finding is not."""
        state.discard_failing_members = True
        stubs.discard_seeds = {43}
        payload = worker._run_campaign()
        row = [r for r in payload["report"] if r["seed"] == 43][0]
        assert row["run_name"] is None
        assert row["surface_gate_passed"] == 1.0  # from the stub summary
        assert "surface gate" in row["detail"]


class TestPhase1Check:
    """Page 3's "Stop at Phase-1 Swap" toggle, at the end of Phase 1."""

    def test_abort_is_armed_by_the_stop_flag(self, worker, state, stubs):
        state.stop_at_phase1_swap = True
        worker._run_campaign()
        assert stubs.abort_flags == [True, True, True]

    def test_discard_alone_does_not_arm_it(self, worker, state, stubs):
        """A new material with the discard on must not lose every member."""
        state.discard_failing_members = True
        worker._run_campaign()
        assert stubs.abort_flags == [False, False, False]

    def test_abort_is_off_by_default(self, worker, stubs):
        worker._run_campaign()
        assert stubs.abort_flags == [False, False, False]

    def test_stopped_member_is_discarded_and_the_campaign_goes_on(
        self, worker, state, stubs,
    ):
        state.stop_at_phase1_swap = True
        stubs.phase1_ratio = {43: 77.2}
        payload = worker._run_campaign()
        statuses = {r["seed"]: r["status"] for r in payload["report"]}
        assert statuses == {
            42: "exported", 43: "phase1_discarded", 44: "exported",
        }
        # Never offered for export, so it claims no slot.
        assert [seed for seed, _ in stubs.exports] == [42, 44]
        row = [r for r in payload["report"] if r["seed"] == 43][0]
        assert row["run_name"] is None
        assert row["surface_phase1_thermal_ratio"] == 77.2
        assert "77.2x" in row["detail"]
        assert "stopped" in row["detail"]

    def test_unarmed_member_exports_with_the_warning_on_its_row(
        self, worker, stubs,
    ):
        stubs.phase1_ratio = {43: 77.2, 44: 1.7}
        payload = worker._run_campaign()
        rows = {r["seed"]: r for r in payload["report"]}
        assert [r["status"] for r in rows.values()] == ["exported"] * 3
        assert rows[43]["surface_phase1_thermal_ratio"] == 77.2
        assert "Stop at Phase-1 Swap is off" in rows[43]["detail"]
        # Below the limit: the value is reported, with no warning.
        assert rows[44]["surface_phase1_thermal_ratio"] == 1.7
        assert rows[44]["detail"] == ""

    def test_warning_rides_along_a_gate_discard(self, worker, state, stubs):
        """An armed member below the limit can still fail the gate."""
        state.discard_failing_members = True
        state.stop_at_phase1_swap = True
        stubs.phase1_ratio = {43: 2.0}
        stubs.discard_seeds = {43}
        payload = worker._run_campaign()
        row = [r for r in payload["report"] if r["seed"] == 43][0]
        assert row["status"] == "gate_discarded"
        assert row["detail"].startswith("surface gate:")
        assert "Phase-1" not in row["detail"]

    def test_note_quotes_the_members_limit(self, worker, state, stubs):
        """The report judges a member by the limit its config records."""
        state.training_config = TrainingConfig(
            seed=42, root_seed=42, phase1_thermal_ratio_limit=100.0,
        )
        stubs.phase1_ratio = {43: 77.2}
        payload = worker._run_campaign()
        row = [r for r in payload["report"] if r["seed"] == 43][0]
        assert row["surface_phase1_thermal_ratio"] == 77.2
        assert row["detail"] == ""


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

        def _export_then_stop(member_state, om, created_by=None, **kw):
            dest = original(member_state, om, created_by=created_by, **kw)
            worker.stop_requested.set()
            return dest

        monkeypatch.setattr(
            campaign_mod, "export_campaign_member", _export_then_stop,
        )
        payload = worker._run_campaign()
        assert len(payload["report"]) == 1
        assert payload["stopped_early"] is True


class TestStagingTreeLifecycle:
    """Every member hands its staging tree back, or says why it kept it.

    Before 2026-08-11 none of them did: each member's ``mkdtemp`` tree
    outlived the campaign, so an overnight run stranded one tree per
    seed and the temp area only ever grew.
    """

    def test_exported_members_release_their_tree(self, worker, stubs):
        worker._run_campaign()
        assert len(stubs.dirs) == 3
        assert [d.exists() for d in stubs.dirs] == [False, False, False]

    def test_the_last_member_releases_too(self, worker, stubs):
        """Finalize already copied it out; the page folds by destination."""
        payload = worker._run_campaign()
        assert payload["last_destination"].endswith("JCPINN_SS316_044")
        assert not stubs.dirs[-1].exists()

    def test_train_failure_keeps_its_tree_for_diagnosis(self, worker, stubs):
        stubs.fail_train = {43}
        worker._run_campaign()
        kept = stubs.dirs[1]
        assert kept.exists(), "a diverged member's evidence must survive"
        assert not stubs.dirs[0].exists()
        assert not stubs.dirs[2].exists()

    def test_blocked_export_keeps_its_tree_for_diagnosis(self, worker, stubs):
        stubs.block_export = {43}
        worker._run_campaign()
        assert stubs.dirs[1].exists()
        assert not stubs.dirs[0].exists()
        assert not stubs.dirs[2].exists()

    def test_stopped_member_keeps_its_partial_tree(self, worker, stubs):
        stubs.stop_on = 43
        worker._run_campaign()
        assert not stubs.dirs[0].exists()
        assert stubs.dirs[1].exists()

    def test_campaign_sweeps_once_before_the_first_member(
        self, worker, stubs,
    ):
        worker._run_campaign()
        assert stubs.swept == 1


class TestResourceLine:
    """The per-member instrument: one line, never able to end a campaign."""

    def test_one_line_per_member(self, worker, stubs, caplog):
        with caplog.at_level("INFO", logger=cw_mod.logger.name):
            worker._run_campaign()
        lines = [r for r in caplog.records if "resources:" in r.getMessage()]
        assert len(lines) == 3
        assert "seed=42" in lines[0].getMessage()
        assert "seed=44" in lines[-1].getMessage()

    def test_failed_members_are_measured_too(self, worker, stubs, caplog):
        """A leak that only shows on the failure path must still show."""
        stubs.fail_train = {43}
        with caplog.at_level("INFO", logger=cw_mod.logger.name):
            worker._run_campaign()
        lines = [r for r in caplog.records if "resources:" in r.getMessage()]
        assert len(lines) == 3

    def test_retained_trees_are_counted(self, worker, stubs, caplog):
        stubs.block_export = {42, 43}
        with caplog.at_level("INFO", logger=cw_mod.logger.name):
            worker._run_campaign()
        lines = [r.getMessage() for r in caplog.records
                 if "resources:" in r.getMessage()]
        assert "trees kept 1" in lines[0]
        assert "trees kept 2" in lines[1]
        assert "trees kept 2" in lines[2]

    def test_deltas_are_against_the_first_member(self, worker, stubs, caplog):
        """Member 1 sets the baseline, so it carries no delta of its own."""
        with caplog.at_level("INFO", logger=cw_mod.logger.name):
            worker._run_campaign()
        lines = [r.getMessage() for r in caplog.records
                 if "resources:" in r.getMessage()]
        assert "(+" not in lines[0] and "(-" not in lines[0]

    def test_unreadable_counters_degrade_to_na(
        self, worker, stubs, caplog, monkeypatch,
    ):
        monkeypatch.setattr(
            cw_mod, "_resource_snapshot",
            lambda device: {"rss": None, "cuda_alloc": None,
                            "cuda_peak": None, "cuda_reserved": None},
        )
        with caplog.at_level("INFO", logger=cw_mod.logger.name):
            payload = worker._run_campaign()
        lines = [r.getMessage() for r in caplog.records
                 if "resources:" in r.getMessage()]
        assert "RSS n/a" in lines[0]
        assert [r["status"] for r in payload["report"]] == ["exported"] * 3

    def test_a_broken_instrument_never_ends_the_campaign(
        self, worker, stubs, monkeypatch,
    ):
        def _boom(device):
            raise RuntimeError("psutil exploded")

        monkeypatch.setattr(cw_mod, "_resource_snapshot", _boom)
        payload = worker._run_campaign()
        assert [r["status"] for r in payload["report"]] == ["exported"] * 3

    def test_cpu_runs_report_host_memory_only(self):
        snap = cw_mod._resource_snapshot("cpu")
        assert snap["cuda_alloc"] is None
        assert snap["cuda_peak"] is None


class TestJanitor:
    """The age-gated backstop for trees kept for diagnosis."""

    @pytest.fixture
    def temp_root(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            cw_mod.tempfile, "gettempdir", lambda: str(tmp_path),
        )
        return tmp_path

    @staticmethod
    def _tree(root, name, age_s):
        import os

        d = root / name
        d.mkdir()
        (d / "checkpoint_final.pt").write_bytes(b"x" * 16)
        stamp = time.time() - age_s
        os.utime(d, (stamp, stamp))
        return d

    def test_removes_trees_past_the_age_gate(self, temp_root):
        old = self._tree(temp_root, "jcpinn_campaign_old", 10 * 24 * 3600)
        cw_mod._sweep_stale_member_trees()
        assert not old.exists()

    def test_keeps_trees_inside_the_window(self, temp_root):
        """A concurrent session's live tree is never a sweep target."""
        fresh = self._tree(temp_root, "jcpinn_campaign_live", 3600)
        cw_mod._sweep_stale_member_trees()
        assert fresh.exists()

    def test_never_touches_single_run_trees(self, temp_root):
        """``jcpinn_`` trees hold unexported runs — not ours to collect."""
        single = self._tree(temp_root, "jcpinn_abc123", 30 * 24 * 3600)
        cw_mod._sweep_stale_member_trees()
        assert single.exists()

    def test_ignores_unrelated_entries(self, temp_root):
        other = self._tree(temp_root, "dynamat_ood_surfaces_x", 30 * 24 * 3600)
        stray = temp_root / "jcpinn_campaign_notadir"
        stray.write_text("file, not a directory")
        cw_mod._sweep_stale_member_trees()
        assert other.exists()
        assert stray.exists()

    def test_one_undeletable_tree_does_not_stop_the_sweep(
        self, temp_root, monkeypatch,
    ):
        first = self._tree(temp_root, "jcpinn_campaign_aaa", 10 * 24 * 3600)
        second = self._tree(temp_root, "jcpinn_campaign_bbb", 10 * 24 * 3600)
        real_rmtree = cw_mod.shutil.rmtree

        def _rmtree(path, *a, **k):
            if Path(path) == first:
                raise OSError("permission denied")
            return real_rmtree(path, *a, **k)

        monkeypatch.setattr(cw_mod.shutil, "rmtree", _rmtree)
        cw_mod._sweep_stale_member_trees()
        assert first.exists()
        assert not second.exists()
