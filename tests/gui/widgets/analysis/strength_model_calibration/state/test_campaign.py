"""Tests for state.campaign — unattended member export + report rows.

``export_campaign_member`` is the campaign's validate-first gate; a
member that fails the pre-flight or SHACL must never reach finalize,
and the refusal must carry its reasons for the campaign report.  The
writer/validator stack is stubbed at its source modules — these tests
pin the *orchestration* (order, short-circuits, reason threading),
not the writers themselves, which have their own suites.

``build_report_row`` is the report's only row constructor: absent
gate keys must read back ``None`` ("gate unknown"), never a
fabricated number.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
    campaign as cp,
)


# ============================================================================
# build_report_row
# ============================================================================

_FULL_SUMMARY = {
    "surface_gate_passed": 1.0,
    "surface_rate_inversions": 0.0,
    "surface_max_inversion_depth_mpa": 0.0,
    "surface_rate_spread_frac": 0.22,
    "surface_f_temp_ratio": 0.89,
    "surface_delta_swing_mpa": 20.0,
    "RMSE_median": 51.3,
    "CCC_median": 0.929,
}


class TestBuildReportRow:

    def test_full_summary_quotes_every_key(self):
        row = cp.build_report_row(42, "JCPINN_SS316_006", "exported",
                                  summary=_FULL_SUMMARY)
        assert row["seed"] == 42
        assert row["run_name"] == "JCPINN_SS316_006"
        assert row["status"] == "exported"
        for key, value in _FULL_SUMMARY.items():
            assert row[key] == value

    def test_absent_gate_reads_none_not_zero(self):
        """Gate unknown must never be conflated with gate failed."""
        row = cp.build_report_row(7, None, "export_blocked",
                                  summary={"RMSE_median": 50.0})
        assert row["surface_gate_passed"] is None
        assert row["RMSE_median"] == 50.0

    def test_no_summary_at_all(self):
        row = cp.build_report_row(7, None, "train_failed", detail="boom")
        assert row["run_name"] is None
        assert row["detail"] == "boom"
        assert all(
            row[k] is None for k in _FULL_SUMMARY
        )

    def test_phase1_ratio_is_quoted(self):
        row = cp.build_report_row(
            7, None, "phase1_discarded",
            summary={"surface_phase1_thermal_ratio": 77.2},
        )
        assert row["surface_phase1_thermal_ratio"] == 77.2


class TestPhase1Note:

    @pytest.mark.parametrize("ratio", [None, float("nan"), 1.7, 3.0])
    def test_silent_when_unread_or_within_the_limit(self, ratio):
        assert cp.phase1_note(ratio) == ""
        assert cp.phase1_note(ratio, stopped=True) == ""

    def test_trained_on(self):
        note = cp.phase1_note(77.23)
        assert "77.2x" in note and "limit 3" in note
        assert "Stop at Phase-1 Swap is off" in note

    def test_stopped(self):
        note = cp.phase1_note(3.4, stopped=True)
        assert "3.4x" in note
        assert "training stopped at the end of Phase 1" in note

    def test_quotes_the_members_own_limit(self):
        assert cp.phase1_note(5.0, limit=10.0) == ""
        assert "limit 4" in cp.phase1_note(5.0, limit=4.0)

    def test_unchecked_member_has_no_note(self):
        assert cp.phase1_note(77.2, limit=None) == ""


# ============================================================================
# export_campaign_member
# ============================================================================

class _Recorder:
    """Record calls to the stubbed writer stack, in order."""

    def __init__(self):
        self.calls: list[str] = []


@pytest.fixture
def stack(monkeypatch, tmp_path):
    """Stub the writer/preflight/SHACL stack at its source modules."""
    from dynamat.gui.widgets.analysis.strength_model_calibration.state import (
        _artefact_preflight, _export_validation, calibration_writer,
    )

    rec = _Recorder()
    destination = tmp_path / "single_seed" / "JCPINN_SS316_006"
    staged = tmp_path / "staged"

    def _claim(state, ontology_manager=None, base_dir=None):
        rec.calls.append("claim")
        destination.mkdir(parents=True, exist_ok=True)
        return destination

    def _prepare(state, om, destination=None, is_active=None,
                 created_by=None, **kw):
        rec.calls.append(f"prepare(is_active={is_active})")
        return staged

    def _verify(output_dir, run_name, seed_dirs=None):
        rec.calls.append("verify")
        return rec.preflight_issues

    def _validate(dest, om):
        rec.calls.append("shacl")
        return rec.shacl_results

    def _finalize(state, dest, **kw):
        rec.calls.append("finalize")
        return dest

    rec.preflight_issues = []
    rec.shacl_results = {}

    monkeypatch.setattr(
        calibration_writer, "claim_calibration_slot", _claim)
    monkeypatch.setattr(
        calibration_writer, "prepare_calibration_artefacts", _prepare)
    monkeypatch.setattr(
        calibration_writer, "finalize_calibration_export", _finalize)
    monkeypatch.setattr(
        _artefact_preflight, "verify_staged_artefacts", _verify)
    monkeypatch.setattr(
        _export_validation, "validate_export_tree", _validate)
    rec.destination = destination
    return rec


class TestExportCampaignMember:

    def test_happy_path_runs_the_full_gate_in_order(self, stack):
        result = cp.export_campaign_member(
            SimpleNamespace(), "OM", created_by="dyn:User_1",
        )
        assert result == stack.destination
        assert stack.calls == [
            "claim", "prepare(is_active=False)", "verify", "shacl",
            "finalize",
        ]

    def test_preflight_issue_blocks_before_shacl_and_finalize(self, stack):
        stack.preflight_issues = ["card head != checkpoint head"]
        with pytest.raises(cp.CampaignExportBlocked) as exc:
            cp.export_campaign_member(SimpleNamespace(), "OM")
        assert "pre-flight: card head != checkpoint head" in exc.value.reasons
        assert "shacl" not in stack.calls
        assert "finalize" not in stack.calls

    def test_shacl_violation_blocks_finalize_with_reasons(self, stack):
        violation = SimpleNamespace(message="minCount 1 on dyn:forMaterial")
        stack.shacl_results = {
            Path("x/card.ttl"): SimpleNamespace(violations=[violation]),
        }
        with pytest.raises(cp.CampaignExportBlocked) as exc:
            cp.export_campaign_member(SimpleNamespace(), "OM")
        assert any("minCount 1" in r for r in exc.value.reasons)
        assert "finalize" not in stack.calls

    def test_shacl_warnings_do_not_block(self, stack):
        """Only violations block — mirroring the Export page's gate."""
        stack.shacl_results = {
            Path("x/card.ttl"): SimpleNamespace(violations=[]),
        }
        cp.export_campaign_member(SimpleNamespace(), "OM")
        assert "finalize" in stack.calls


def _member(gate):
    """A member state whose assessment records *gate* (None = absent)."""
    summary = {} if gate is None else {"surface_gate_passed": gate}
    return SimpleNamespace(assessment={"summary": summary})


class TestDiscardFailingGate:
    """``dyn:hasDiscardFailingMembers`` — opt-in refusal of gate failures."""

    def test_failing_member_is_refused_without_claiming_a_slot(self, stack):
        """A discard must cost no run number.

        The slot is claimed by creating the directory, so claiming and
        then releasing would leave the campaign's contiguous numbering
        with holes nothing records the meaning of.
        """
        with pytest.raises(cp.CampaignExportBlocked) as exc:
            cp.export_campaign_member(
                _member(0.0), "OM", discard_failing_gate=True,
            )
        assert stack.calls == []
        assert any(r.startswith("surface gate:") for r in exc.value.reasons)

    def test_passing_member_exports_normally(self, stack):
        result = cp.export_campaign_member(
            _member(1.0), "OM", discard_failing_gate=True,
        )
        assert result == stack.destination
        assert "finalize" in stack.calls

    def test_absent_gate_never_discards(self, stack):
        """Unknown is not failed.

        Dropping a member's artefacts on a reading the assessor could
        not produce is the one irreversible way to be wrong here, so an
        unevaluable gate exports and lets the card say nothing.
        """
        cp.export_campaign_member(
            _member(None), "OM", discard_failing_gate=True,
        )
        assert "finalize" in stack.calls

    def test_default_keeps_failing_members(self, stack):
        """Off by default: the failure is a finding, recorded not acted on."""
        result = cp.export_campaign_member(_member(0.0), "OM")
        assert result == stack.destination
        assert "finalize" in stack.calls

    def test_reason_prefix_lets_the_worker_tell_a_discard_from_a_block(
        self, stack,
    ):
        """The worker keys ``gate_discarded`` off this prefix.

        Pinned because the two outcomes travel in the same exception
        and only the reason text separates "the filter worked" from
        "the export broke".
        """
        with pytest.raises(cp.CampaignExportBlocked) as discard:
            cp.export_campaign_member(
                _member(0.0), "OM", discard_failing_gate=True,
            )
        stack.preflight_issues = ["card head != checkpoint head"]
        with pytest.raises(cp.CampaignExportBlocked) as block:
            cp.export_campaign_member(
                _member(1.0), "OM", discard_failing_gate=True,
            )
        assert all(r.startswith("surface gate:") for r in discard.value.reasons)
        assert not any(
            r.startswith("surface gate:") for r in block.value.reasons
        )


# ============================================================================
# Slot claiming (concurrent campaigns)
# ============================================================================

class TestSlotClaim:
    """Two concurrent writers must never be handed the same slot.

    Concurrent seed campaigns on one workstation run the same config
    on the same hardware, so their members finish in near lockstep and
    their exports queue together — the collision window is the common
    case, not a rare one.  A resolve-only allocation hands both the
    same number and finalize (``copytree(dirs_exist_ok=True)``) then
    interleaves their files into one folder, producing a run whose
    card describes one network and whose checkpoint is another.
    """

    def _state(self, tmp_path):
        """Minimal state the destination resolver can name a run from."""
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_state import (
            CalibrationState,
        )
        s = CalibrationState()
        s.material_name = "SS316"
        s.material_uri = "https://dynamat.utep.edu/ontology#SS316"
        s.method_uri = "https://dynamat.utep.edu/ontology#PINN"
        return s

    def test_second_claim_skips_the_first(self, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            claim_calibration_slot,
        )
        state = self._state(tmp_path)
        first = claim_calibration_slot(state, base_dir=tmp_path)
        # Nothing has been written into `first` yet — exactly the
        # window a resolve-only allocation would collide in.
        second = claim_calibration_slot(state, base_dir=tmp_path)
        assert first != second
        assert first.exists() and second.exists()

    def test_claims_are_contiguous(self, tmp_path):
        from dynamat.gui.widgets.analysis.strength_model_calibration.state.calibration_writer import (
            claim_calibration_slot,
        )
        state = self._state(tmp_path)
        names = [
            claim_calibration_slot(state, base_dir=tmp_path).name
            for _ in range(3)
        ]
        seqs = [int(n.rsplit("_", 1)[-1]) for n in names]
        assert seqs == [seqs[0], seqs[0] + 1, seqs[0] + 2]

    def test_blocked_export_releases_the_slot(self, stack):
        """A member that never ships must not burn its number."""
        stack.preflight_issues = ["card head != checkpoint head"]
        with pytest.raises(cp.CampaignExportBlocked):
            cp.export_campaign_member(SimpleNamespace(), "OM")
        assert not stack.destination.exists(), (
            "an empty claimed slot must be released for the next member"
        )
