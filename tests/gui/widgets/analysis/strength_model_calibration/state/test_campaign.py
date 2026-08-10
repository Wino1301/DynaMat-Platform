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

    def _resolve(state, ontology_manager=None, **kw):
        rec.calls.append("resolve")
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
        calibration_writer, "resolve_calibration_destination", _resolve)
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
            "resolve", "prepare(is_active=False)", "verify", "shacl",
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
