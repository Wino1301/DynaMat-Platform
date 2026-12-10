"""
Tests for :mod:`dynamat.mechanical.shpb.report`, the headless run dashboard.

Synthetic service results (a ``SimpleNamespace`` with the
:class:`~dynamat.services.shpb_tests.SHPBSaveResult` attributes the row
builder reads, real :class:`~dynamat.mechanical.shpb.checks.CheckResult`
items) become rows; nothing runs an analysis.

Validates that:
- the 1-wave results (E, the 0.2 % offset yield, peak, plateau rate,
  flow stress, 1w-3w RMS) come out of a bilinear curve as constructed;
- the row builder maps the run status (saved / dry-run / asked / failed)
  and labels the ensemble columns ``n/a (User)`` / ``n/a (replay)`` /
  ``n/a (asked)`` when no pass 2 ran;
- every flag rule fires just past its threshold and not at it (bound
  distance, pass-2 std, member agreement, session MAD, striker velocity,
  toe strain, E/reference, a failed check, default detection, a window at
  the record edge, the equilibrium spread);
- the session median / scaled MAD, its floor and the minimum session
  size;
- the rebuild reads every row file of a directory (skipping damaged and
  foreign ones, reading version 1 rows without their gauges) into
  ``runs.csv``, ``run_data.json`` and ``index.html``, the page carrying
  the same data; no thumbnail or session PNG is drawn;
- ``report.json`` keeps the title, subtitle and creation time across
  rebuilds; the title defaults to the directory's name;
- the data contract (schema ``dynamat.shpb.run-dashboard/2``): the run
  block, sessions ``S1`` ... in date order with their tests, the test
  entry's keys, the thinned curves, and every flag tier: action (a
  failed run, a cut window), review (bound, ensemble, agreement, session,
  equilibrium, toe, a failed check), info (E vs reference, default
  detection, striker velocity) and known (check 3 on a ``StrainGauge_SHPB_002``
  transmission gauge; another gauge, or that gauge as incident, stays
  review);
- ``analysis_summary`` takes the gauges from the state's gauge mapping,
  else the conditions;
- the template ships as package data and loads with
  ``importlib.resources``; the injected JSON cannot close its script
  element; ``localStorage`` sits behind try/catch; the inline script
  parses (``node --check``, when node is on PATH);
- ``code_sha`` reads a checkout's, a worktree's and a packed ref without
  running git.
"""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.mechanical.shpb import report as R
from dynamat.mechanical.shpb.checks import TOE_STRAIN_FLAG, CheckResult

SESSION = {"test_date": "2026-10-02", "incident_bar": "IncidentBar_A", "transmission_bar": "TransmissionBar_A",
           "striker_bar": "StrikerBar_A"}


def _checks(statuses: str = "PPPPPPPPPPP", toe: float | None = 0.002, timing: float | None = 20.0,
            detail5: str = ""):
    names = {"P": "pass", "W": "warn", "F": "fail", "-": "n/a"}
    results = []
    for number, char in enumerate(statuses, start=1):
        value = toe if number == 11 else timing if number == 8 else None
        detail = detail5 if number == 5 else f"detail {number}"
        results.append(CheckResult(number, f"k{number}", f"check {number}", names[char], value, None, "", detail))
    return SimpleNamespace(results=results)


def _summary(**over):
    s = {**SESSION, "pulse_shaper": "Shaper", "striker_velocity_m_s": 20.0, "striker_length_mm": 457.2,
         "material": "SS316", "n_samples": 125000, "weights": {"toe": 0.63, "timing": 0.27},
         "k_linear": 0.35, "front_threshold": 0.08, "amp_t_over_i": 0.6, "amp_r_over_i": 0.7,
         "e_gpa": 190.0, "e_ref_gpa": 193.0, "yield_mpa": 600.0, "peak_stress_mpa": 1500.0, "max_strain": 0.25,
         "plateau_strain_rate": 1500.0, "flow_stress_mpa": 1300.0, "rms_1w_3w_pct": 3.0, "fbc": 0.93,
         "curves": {}}
    s.update(over)
    return s


def _result(test="DYNML-SS316-0001", **over):
    """A synthetic SHPBSaveResult: a dry-run ensemble analysis with clean numbers."""
    ns = dict(
        test_id=test.replace("-", "_") + "_SHPBTest", specimen_id=test, is_elastic=False, mode="edit",
        dry_run=True, written=False, ok=True, elapsed_s=10.0, errors=(),
        windows={"incident": (30000, 45000), "transmitted": (70000, 85000), "reflected": (60000, 75000)},
        window_source="Computed",
        detection_source={"incident": "session (5)", "transmitted": "session (5)", "reflected": "session (5)"},
        shifts=(1000, -3000), search_bounds=((900, 1100), (-3100, -2900)), stored_shifts=(990, -2990),
        shift_source="Computed", search_region="toe", seed=7,
        alignment_search={"asks": [], "passes": []}, ensemble_spread=(3.0, 4.0), member_agreement=(5, 5),
        checks=_checks(), diagnostics={}, summary=_summary(),
    )
    ns.update(over)
    return SimpleNamespace(**ns)


def _records(*results):
    return R.table_records([R.build_row(r) for r in results])


def _by_test(records):
    return {r["test_id"]: r for r in records}


def _session(n=3, **over_last):
    """*n* clean tests of one session; the last one takes *over_last*."""
    out = [_result(f"DYNML-SS316-{k:04d}", shifts=(1000 + 5 * k, -3000 - 5 * k),
                   search_bounds=((900 + 5 * k, 1100 + 5 * k), (-3100 - 5 * k, -2900 - 5 * k)))
           for k in range(1, n)]
    out.append(_result(f"DYNML-SS316-{n:04d}", **over_last))
    return out


# ============================================================================
# Results from the 1-wave curve
# ============================================================================

class TestCurveResults:
    """A bilinear curve: 200 GPa to 400 MPa (0.2 % strain), then 2 GPa hardening to 20 % strain."""

    @staticmethod
    def _curve():
        strain = np.linspace(0.0, 0.2, 20001)
        stress = np.where(strain <= 0.002, 200e9 * strain, 400e6 + 2e9 * (strain - 0.002))
        rate = np.full_like(strain, 1000.0)
        return strain, stress, rate

    def test_modulus_yield_peak_and_strain(self):
        strain, stress, rate = self._curve()
        out = R.curve_results(strain, stress, rate, None, (5000, 15000))
        assert out["e_gpa"] == pytest.approx(200.0, rel=1e-3)        # fit 10-40 % of peak: elastic branch
        # offset line 200 GPa x (eps - 0.002) meets the hardening branch at eps ~ 0.00402
        assert out["yield_mpa"] == pytest.approx(404.0, rel=5e-3)
        assert out["peak_stress_mpa"] == pytest.approx(796.0, rel=1e-6)
        assert out["max_strain"] == pytest.approx(0.2)

    def test_plateau_rate_flow_stress_and_rms_over_the_science_window(self):
        strain, stress, rate = self._curve()
        out = R.curve_results(strain, stress, rate, stress * 1.05, (5000, 15000))
        assert out["plateau_strain_rate"] == pytest.approx(1000.0)
        assert out["flow_stress_mpa"] == pytest.approx(stress[5000:15000].mean() / 1e6, rel=1e-3)
        expected = 100 * np.sqrt(np.mean((0.05 * stress[5000:15000]) ** 2)) / stress.max()
        assert out["rms_1w_3w_pct"] == pytest.approx(expected)

    def test_without_a_science_window_the_plateau_is_where_the_rate_is_high(self):
        strain, stress, _ = self._curve()
        rate = np.zeros_like(strain)
        rate[100:900] = 2000.0
        rate[:100] = 100.0
        out = R.curve_results(strain, stress, rate, None, None)
        assert out["plateau_strain_rate"] == pytest.approx(2000.0)

    def test_no_curve_gives_blanks(self):
        assert set(R.curve_results(None, None, None, None, None).values()) == {None}

    def test_a_strain_flat_over_the_fitted_branch_gives_no_modulus_but_the_rest(self):
        """The 1-wave strain still zero while the stress passes 10-40 % of its peak (Al6061 #23,
        2026-10-27): the fit used to raise LinAlgError and the whole summary was lost."""
        strain, stress, rate = self._curve()
        strain = np.where(stress < 0.5 * stress.max(), 0.0, strain)
        out = R.curve_results(strain, stress, rate, None, (5000, 15000))
        assert out["e_gpa"] is None and out["yield_mpa"] is None
        assert out["peak_stress_mpa"] == pytest.approx(796.0, rel=1e-6)
        assert out["flow_stress_mpa"] is not None and out["plateau_strain_rate"] == pytest.approx(1000.0)

    def test_a_non_finite_strain_over_the_fitted_branch_gives_no_modulus(self):
        strain, stress, rate = self._curve()
        strain = strain.copy()
        strain[100] = np.nan               # inside the 10-40 % branch (samples 40-159)
        out = R.curve_results(strain, stress, rate, None, (5000, 15000))
        assert out["e_gpa"] is None
        assert out["peak_stress_mpa"] == pytest.approx(796.0, rel=1e-6)


# ============================================================================
# The row
# ============================================================================

class TestBuildRow:

    @pytest.mark.parametrize("over, status", [
        ({}, "dry-run"),
        ({"written": True, "dry_run": False}, "saved"),
        ({"ok": False, "errors": ("Alignment: the box excludes the optimum; give bounds",),
          "alignment_search": {"asks": [{"key": "bounds"}]}}, "asked"),
        ({"ok": False, "errors": ("No specimen record",)}, "failed"),
    ])
    def test_status(self, over, status):
        assert R.build_row(_result(**over))["status"] == status

    def test_ensemble_columns_carry_the_numbers(self):
        rec = _records(_result())[0]
        assert (rec["ensemble_std_t"], rec["ensemble_std_r"], rec["member_agreement"]) == (3.0, 4.0, "5/5")

    @pytest.mark.parametrize("over, note", [
        ({"shift_source": "User", "ensemble_spread": None, "member_agreement": None}, "n/a (User)"),
        ({"ensemble_spread": None, "member_agreement": None, "search_region": "stored"}, "n/a (replay)"),
        ({"ensemble_spread": None, "member_agreement": None, "ok": False,
          "alignment_search": {"asks": [{"key": "bounds"}]}}, "n/a (asked)"),
    ])
    def test_no_pass_two_is_labelled(self, over, note):
        rec = _records(_result(**over))[0]
        assert rec["ensemble_std_t"] == rec["ensemble_std_r"] == rec["member_agreement"] == note

    def test_identity_detection_alignment_results_checks(self):
        rec = _records(_result(checks=_checks("-PFPPPPPWPP")))[0]
        assert rec["material"] == "SS316" and rec["striker_velocity_m_s"] == 20.0
        assert (rec["start_incident"], rec["start_transmitted"], rec["start_reflected"]) == (30000, 70000, 60000)
        assert rec["detection_source"] == "session (5)"
        assert rec["bounds_t"] == "[900, 1100]" and rec["bound_dist_t_pct"] == pytest.approx(100.0)
        assert rec["e_over_ref"] == pytest.approx(190 / 193)
        assert rec["toe_strain_pct"] == pytest.approx(0.2) and rec["timing_rms"] == 20.0
        assert rec["checks"] == "-PFPPPPPWPP"

    def test_a_pinned_box_has_no_bound_distance(self):
        rec = _records(_result(shift_source="User", search_bounds=((1000, 1000), (-3000, -3000)),
                               ensemble_spread=None, member_agreement=None))[0]
        assert rec["bound_dist_t_pct"] == rec["bound_dist_r_pct"] == "pinned"
        assert "bound_dist_t_pct" not in rec["flags"]

    def test_an_elastic_test_has_no_reflected_columns(self):
        rec = _records(_result("ELASTIC", test_id="ELASTIC_SHPB_20260411_0001", specimen_id=None,
                               is_elastic=True, shifts=(500, 0), search_bounds=((400, 600), (-100, 100)),
                               windows={"incident": (1, 2), "transmitted": (3, 4)},
                               ensemble_spread=(2.0, 0.0)))[0]
        assert rec["shift_r"] == rec["start_reflected"] == rec["ensemble_std_r"] == "n/a"

    def test_a_failed_analysis_still_gives_a_row(self):
        row = R.build_row(SimpleNamespace(test_id="DYNML_X_0001_SHPBTest", specimen_id="DYNML-X-0001",
                                          errors=("Raw CSV missing",), ok=False))
        rec = R.table_records([row])[0]
        assert rec["status"] == "failed" and rec["flags"]["status"] == "failed: Raw CSV missing"


# ============================================================================
# Flag thresholds
# ============================================================================

class TestFlagThresholds:

    def test_constants(self):
        assert (R.BOUND_NEAR_FRACTION, R.ENSEMBLE_STD_MAX, R.MIN_AGREEING_MEMBERS) == (0.10, 50.0, 4)
        assert (R.SESSION_MAD_LIMIT, R.SESSION_MIN_TESTS) == (3.0, 3)
        assert (R.STRIKER_VELOCITY_TOLERANCE, R.E_REFERENCE_TOLERANCE) == (0.10, 0.30)
        assert TOE_STRAIN_FLAG == 0.015

    def test_a_clean_result_has_no_flag(self):
        assert _records(_result())[0]["flags"] == {}

    @pytest.mark.parametrize("shift, flagged", [(1009, True), (1011, False)])
    def test_shift_within_ten_percent_of_a_bound(self, shift, flagged):
        # box (1000, 1200): half-width 100; 1009 is 9 %, 1011 is 11 % from the low bound
        rec = _records(_result(shifts=(shift, -3000), search_bounds=((1000, 1200), (-3100, -2900))))[0]
        assert ("bound_dist_t_pct" in rec["flags"]) is flagged

    def test_an_operator_shift_outside_the_box_is_not_on_a_bound(self):
        # the operator's T 1500 lies outside the box; the search's own 1100 sits mid-box
        rec = _records(_result(shifts=(1500, -3000), computed_shifts=(1100, -3000), shift_source="User",
                               search_bounds=((1000, 1200), (-3100, -2900))))[0]
        assert rec["bound_dist_t_pct"] == pytest.approx(100.0)
        assert "bound_dist_t_pct" not in rec["flags"]
        assert (rec["shift_t"], rec["computed_shift_t"]) == (1500, 1100)

    def test_the_computed_shift_on_a_bound_still_flags_beside_an_operator_shift(self):
        rec = _records(_result(shifts=(1100, -3000), computed_shifts=(1009, -3000), shift_source="User",
                               search_bounds=((1000, 1200), (-3100, -2900))))[0]
        assert "bound_dist_t_pct" in rec["flags"]

    def test_the_page_carries_the_computed_pair(self):
        rows = [R.build_row(_result(shifts=(1500, -3000), computed_shifts=(1100, -3000), shift_source="User"))]
        entry = R.dashboard_data(rows, title="t")["tests"][0]
        assert entry["alignment"]["computed_shifts"] == [1100, -3000]
        assert entry["alignment"]["shifts"] == [1500, -3000]

    @pytest.mark.parametrize("std, flagged", [(50.0, False), (50.5, True)])
    def test_pass_two_std(self, std, flagged):
        rec = _records(_result(ensemble_spread=(3.0, std)))[0]
        assert ("ensemble_std_r" in rec["flags"]) is flagged

    @pytest.mark.parametrize("agree, flagged", [(4, False), (3, True)])
    def test_member_agreement(self, agree, flagged):
        rec = _records(_result(member_agreement=(agree, 5)))[0]
        assert ("member_agreement" in rec["flags"]) is flagged

    @pytest.mark.parametrize("toe, flagged", [(0.015, False), (0.0151, True)])
    def test_toe_strain(self, toe, flagged):
        rec = _records(_result(checks=_checks(toe=toe)))[0]
        assert ("toe_strain_pct" in rec["flags"]) is flagged

    @pytest.mark.parametrize("e, flagged", [(193 * 1.29, False), (193 * 1.31, True), (193 * 0.69, True)])
    def test_modulus_against_the_reference(self, e, flagged):
        rec = _records(_result(summary=_summary(e_gpa=e)))[0]
        assert ("e_over_ref" in rec["flags"]) is flagged

    def test_no_reference_no_flag(self):
        rec = _records(_result(summary=_summary(e_gpa=50.0, e_ref_gpa=None)))[0]
        assert rec["e_over_ref"] is None and "e_over_ref" not in rec["flags"]

    def test_a_failed_check(self):
        rec = _records(_result(checks=_checks("PPFPPPPPWPP")))[0]
        assert rec["flags"]["checks"] == "failed: 3 check 3"
        assert "checks" not in _records(_result(checks=_checks("PPWPPPPPWPP")))[0]["flags"]

    def test_default_detection_parameters(self):
        rec = _records(_result(detection_source={"incident": "default", "transmitted": "session (5)",
                                                 "reflected": "default"}))[0]
        assert rec["flags"]["detection_source"] == "default detection parameters (incident, reflected)"
        user = _records(_result(window_source="User", detection_source={"incident": "default"}))[0]
        assert "detection_source" not in user["flags"]

    def test_a_window_at_the_record_edge_or_a_cut_lobe(self):
        rec = _records(_result(windows={"incident": (0, 15000), "transmitted": (110000, 125000),
                                        "reflected": (60000, 75000)}))[0]
        assert {"start_incident", "start_transmitted"} <= set(rec["flags"])
        assert "start_reflected" not in rec["flags"]
        cut = _records(_result(checks=_checks("PPPPFPPPPPP", detail5="reflected: margin 120, dropped 0.00%")))[0]
        assert cut["flags"]["start_reflected"].startswith("segment cuts the pulse")

    def test_striker_velocity_off_the_session(self):
        ok = _records(*_session(3, summary=_summary(striker_velocity_m_s=21.9)))
        assert not any("striker_velocity_m_s" in r["flags"] for r in ok)
        off = _records(*_session(3, summary=_summary(striker_velocity_m_s=22.1)))
        assert "striker_velocity_m_s" in off[-1]["flags"]

    def test_equilibrium_outside_the_session_spread(self):
        sess = [_result(f"DYNML-SS316-{k:04d}", summary=_summary(fbc=0.90 + 0.01 * k)) for k in range(1, 5)]
        sess.append(_result("DYNML-SS316-0005", summary=_summary(fbc=0.60)))
        recs = _by_test(_records(*sess))
        assert "fbc" in recs["DYNML_SS316_0005_SHPBTest"]["flags"]
        assert not any("fbc" in r["flags"] for t, r in recs.items() if t != "DYNML_SS316_0005_SHPBTest")


# ============================================================================
# Session median / MAD
# ============================================================================

class TestSessionMad:

    def test_needs_three_tests(self):
        assert R.session_spread([1.0, 2.0], 0.0) is None
        assert R.session_spread([1.0, None, 2.0, float("nan")], 0.0) is None

    def test_median_and_scaled_mad(self):
        med, mad = R.session_spread([100, 110, 120, 130, 1000], 0.0)
        assert med == 120 and mad == pytest.approx(1.4826 * 10)

    def test_floor(self):
        assert R.session_spread([1000, 1000, 1001], 10.0) == (1000, 10.0)

    def test_deviation(self):
        assert R.mad_deviation(150, (120, 10)) == (30, 3.0)
        assert R.mad_deviation(None, (120, 10)) is None and R.mad_deviation(1, None) is None
        assert R.mad_deviation(5, (5, 0.0)) == (0, 0.0)
        assert R.mad_deviation(6, (5, 0.0))[1] == float("inf")

    def test_session_columns_and_the_three_mad_flag(self):
        # T: 1005, 1010, 1015, 1020 and the last at 1100: median 1015, MAD 1.4826 x 5 -> floor 10
        tests = [_result(f"DYNML-SS316-{k:04d}", shifts=(1000 + 5 * k, -3000),
                         search_bounds=((800, 1300), (-3100, -2900))) for k in range(1, 5)]
        tests.append(_result("DYNML-SS316-0005", shifts=(1100, -3000), search_bounds=((800, 1300), (-3100, -2900))))
        recs = _by_test(_records(*tests))
        last = recs["DYNML_SS316_0005_SHPBTest"]
        assert last["session_dev_t"] == pytest.approx(85.0) and last["session_dev_t_mad"] == pytest.approx(8.5)
        assert "session_dev_t_mad" in last["flags"] and "session_dev_r_mad" not in last["flags"]
        within = recs["DYNML_SS316_0004_SHPBTest"]
        assert within["session_dev_t_mad"] == pytest.approx(0.5) and "session_dev_t_mad" not in within["flags"]

    def test_a_session_of_two_is_not_judged(self):
        recs = _records(_result("DYNML-SS316-0001"), _result("DYNML-SS316-0002", shifts=(5000, -3000)))
        assert all(r["session_dev_t"] is None for r in recs)

    def test_sessions_split_by_date_bars_and_striker(self):
        a = _result("DYNML-SS316-0001")
        b = _result("DYNML-SS316-0002", summary=_summary(striker_bar="StrikerBar_B"))
        c = _result("DYNML-SS316-0003", summary=_summary(test_date="2026-10-03"))
        assert len({r["session"] for r in _records(a, b, c)}) == 3
        assert R.session_key(R.build_row(a)) == "2026-10-02 | IncidentBar_A | TransmissionBar_A | StrikerBar_A"


# ============================================================================
# The rebuild: rows -> runs.csv, run_data.json, index.html
# ============================================================================

def _curves():
    strain = np.linspace(0, 25, 50)
    return {"strain_1w": list(strain), "stress_1w": list(600 + 30 * strain),
            "strain_3w": list(strain), "stress_3w": list(610 + 30 * strain)}


@pytest.fixture
def report_dir(tmp_path):
    for k, over in enumerate(({}, {}, {"checks": _checks("PPFPPPPPWPP")}, {}), start=1):
        result = _result(f"DYNML-SS316-{k:04d}", summary=_summary(curves=_curves()), **over)
        result.diagnostics = {"png": tmp_path / f"DYNML_SS316_{k:04d}_SHPBTest_checks.png"}
        R.write_row(R.build_row(result, tmp_path), tmp_path)
    return tmp_path


def _injected(page: str) -> dict:
    """The JSON the page carries in its run-data script element."""
    text = re.search(r'<script type="application/json" id="run-data">(.*?)</script>', page, re.S).group(1)
    return json.loads(text)


class TestRebuild:

    def test_one_row_file_per_test(self, report_dir):
        assert len(list(report_dir.glob(f"*{R.ROW_SUFFIX}"))) == 4
        row = json.loads((report_dir / "DYNML_SS316_0001_SHPBTest_row.json").read_text(encoding="utf-8"))
        assert row["row_version"] == R.ROW_VERSION == 2
        assert row["diagnostic_png"] == "DYNML_SS316_0001_SHPBTest_checks.png"      # relative link
        assert {"unit", "limits"} <= set(row["checks"][0]) and "thumbnail_png" not in row
        assert not list(report_dir.glob("*.png"))                                  # no thumbnail drawn

    def test_csv_data_and_page_from_every_row(self, report_dir):
        (report_dir / f"broken{R.ROW_SUFFIX}").write_text("{not json", encoding="utf-8")
        (report_dir / f"old{R.ROW_SUFFIX}").write_text(json.dumps({"row_version": 0, "test_id": "X"}),
                                                       encoding="utf-8")
        paths = R.rebuild_dashboard(report_dir)
        assert set(paths) == {"csv", "data", "index"}
        rows = list(csv.DictReader(io.StringIO(paths["csv"].read_text(encoding="utf-8"))))
        assert [r["test_id"] for r in rows] == [f"DYNML_SS316_{k:04d}_SHPBTest" for k in range(1, 5)]
        assert tuple(rows[0]) == R.CSV_COLUMNS
        assert rows[2]["flags"] == "checks: failed: 3 check 3" and rows[0]["flags"] == ""
        data = json.loads(paths["data"].read_text(encoding="utf-8"))
        page = paths["index"].read_text(encoding="utf-8")
        assert _injected(page) == data and "/*__RUN_DATA__*/" not in page
        assert page.startswith("<!doctype html>") and '<meta charset="utf-8">' in page
        assert [t["id"] for t in data["tests"]] == [r["test_id"] for r in rows]
        assert data["tests"][0]["diagnostic"] == "DYNML_SS316_0001_SHPBTest_checks.png"   # beside index.html
        assert not list(report_dir.glob("session_*.png"))                                # SVG on the page
        # the only network references are the fonts (system fallbacks offline)
        assert set(re.findall(r"https?://([^/\"']+)", page)) == {"fonts.googleapis.com"}

    def test_update_dashboard_writes_and_rebuilds(self, tmp_path):
        paths = R.update_dashboard(_result(summary=_summary(curves=_curves())), tmp_path)
        assert set(paths) == {"row", "csv", "data", "index"} and all(p.exists() for p in paths.values())

    def test_version_one_rows_still_read(self, tmp_path):
        """A 2026-10-15 row (no gauges, checks without unit / limits) is read; its gauges are unknown."""
        row = R.build_row(_result(checks=_checks("PPFPPPPPPPP")))
        row.update(row_version=1, thumbnail_png="x_thumb.png")
        for check in row["checks"]:
            del check["unit"], check["limits"]
        R.write_row(row, tmp_path)
        test = json.loads(R.rebuild_dashboard(tmp_path)["data"].read_text(encoding="utf-8"))["tests"][0]
        assert test["gauges"] == {"incident": None, "transmission": None}
        assert [(f["key"], f["tier"]) for f in test["flags"]] == [("check_3", "review")]
        assert test["checks"][2]["unit"] is None and test["checks"][2]["limits"] is None


class TestReportInfo:

    def test_title_defaults_to_the_directory_name(self, report_dir):
        data = json.loads(R.rebuild_dashboard(report_dir)["data"].read_text(encoding="utf-8"))
        assert data["run"]["title"] == report_dir.name and data["run"]["subtitle"] is None

    def test_title_and_creation_time_persist_across_rebuilds(self, report_dir):
        R.rebuild_dashboard(report_dir, title="Landing check", subtitle="nine tests")
        first = json.loads((report_dir / R.INFO_FILE).read_text(encoding="utf-8"))
        assert (first["title"], first["subtitle"]) == ("Landing check", "nine tests") and first["created"]
        data = json.loads(R.rebuild_dashboard(report_dir)["data"].read_text(encoding="utf-8"))
        assert (data["run"]["title"], data["run"]["subtitle"]) == ("Landing check", "nine tests")
        assert data["run"]["created"] == first["created"]          # the page keys its verdicts on it

    def test_write_report_info_before_any_row(self, tmp_path):
        """The CLI saves the title first; the service's rebuild then reads it."""
        R.write_report_info(tmp_path / "new", title="Session 12")
        R.update_dashboard(_result(), tmp_path / "new")
        data = json.loads((tmp_path / "new" / R.DATA_FILE).read_text(encoding="utf-8"))
        assert data["run"]["title"] == "Session 12"

    def test_an_empty_string_clears(self, tmp_path):
        R.write_report_info(tmp_path, title="A", subtitle="B")
        assert R.write_report_info(tmp_path, subtitle="")["subtitle"] is None
        assert R.write_report_info(tmp_path)["title"] == "A"


# ============================================================================
# The data contract
# ============================================================================

def _data(*results):
    return R.dashboard_data([R.build_row(r) for r in results], title="t")


def _tiers(test) -> dict[str, str]:
    return {f["key"]: f["tier"] for f in test["flags"]}


class TestDashboardData:

    def test_schema_and_run(self, report_dir):
        data = R.dashboard_data(R.read_rows(report_dir), title="Run", subtitle="sub", created="2026-10-16T09:00:00")
        assert data["schema"] == R.SCHEMA == "dynamat.shpb.run-dashboard/2"
        run = data["run"]
        assert (run["title"], run["subtitle"], run["kind"], run["created"]) == (
            "Run", "sub", "shpb-analyze", "2026-10-16T09:00:00")
        assert run["status"] == {"dry-run": 4} and run["elapsed_s"] == pytest.approx(40.0)
        assert run["method"]["weights"] == {"toe": 0.63, "timing": 0.27} and run["method"]["k_linear"] == 0.35
        assert run["method"]["ensemble"]["agreement_samples"] == 20
        assert run["thresholds"]["session_mad_limit"] == R.SESSION_MAD_LIMIT
        assert run["thresholds"]["toe_strain_flag"] == TOE_STRAIN_FLAG
        assert len(run["dates"]) == 1 and run["code_sha"] and run["rules_version"]

    def test_test_entry_shape(self, report_dir):
        test = R.dashboard_data(R.read_rows(report_dir), title="t")["tests"][0]
        assert set(test) == {"id", "specimen", "material", "session", "status", "mode", "elastic", "elapsed_s",
                             "striker_velocity_m_s", "pulse_shaper", "gauges", "detection", "alignment",
                             "equilibrium", "results", "checks", "flags", "curves", "diagnostic", "errors"}
        assert test["alignment"]["shifts"] == [1000, -3000] and test["alignment"]["agreement"] == [5, 5]
        assert test["results"]["max_strain_pct"] == pytest.approx(25.0)
        assert test["checks"][0] == {"number": 1, "title": "check 1", "status": "pass", "value": None,
                                     "unit": None, "limits": "", "detail": "detail 1"}
        # every second stored point, strain in %, stress in MPa
        assert len(test["curves"]["strain_1w"]) == 25 and test["curves"]["stress_1w"][0] == pytest.approx(600.0)

    def test_sessions_in_date_order_with_their_tests(self):
        late = [_result(f"DYNML-SS316-{k:04d}", summary=_summary(test_date="2026-10-09", striker_velocity_m_s=v))
                for k, v in ((1, 21.0), (2, 20.0), (3, 20.5))]
        early = _result("DYNML-A356-0001", summary=_summary(material="A356", pulse_shaper="Cu"))
        data = _data(*late, early)
        assert [(s["id"], s["date"], len(s["tests"])) for s in data["sessions"]] == [
            ("S1", "2026-10-02", 1), ("S2", "2026-10-09", 3)]
        s1, s2 = data["sessions"]
        assert (s1["judged"], s2["judged"]) == (False, True)                 # SESSION_MIN_TESTS
        assert s1["materials"] == ["A356"] and s1["shapers"] == ["Cu"]
        assert s2["velocity_range"] == [20.0, 21.0] and s2["striker_bar"] == "StrikerBar_A"
        assert s2["tests"] == [f"DYNML_SS316_{k:04d}_SHPBTest" for k in (1, 2, 3)]
        assert {t["id"]: t["session"] for t in data["tests"]}["DYNML_A356_0001_SHPBTest"] == "S1"

    def test_action_tier(self):
        failed = _data(_result(ok=False, errors=("Raw CSV missing",)))["tests"][0]
        assert _tiers(failed)["status"] == "action"
        cut = _data(_result(windows={"incident": (0, 15000), "transmitted": (70000, 85000),
                                     "reflected": (60000, 75000)}))["tests"][0]
        assert _tiers(cut)["start_incident"] == "action"
        assert next(f for f in cut["flags"] if f["key"] == "start_incident")["label"] == "Window cut"

    @pytest.mark.parametrize("over, key", [
        ({"shifts": (1009, -3000), "search_bounds": ((1000, 1200), (-3100, -2900))}, "bound_dist_t_pct"),
        ({"ensemble_spread": (60.0, 4.0)}, "ensemble_std_t"),
        ({"member_agreement": (3, 5)}, "member_agreement"),
        ({"checks": _checks(toe=0.02)}, "toe_strain_pct"),
        ({"checks": _checks("PPPPPPFPPPP")}, "check_7"),
    ])
    def test_review_tier(self, over, key):
        assert _tiers(_data(_result(**over))["tests"][0])[key] == "review"

    def test_review_tier_off_the_session(self):
        tests = [_result(f"DYNML-SS316-{k:04d}", shifts=(1000 + 5 * k, -3000), summary=_summary(fbc=0.90 + 0.01 * k),
                         search_bounds=((800, 1300), (-3100, -2900))) for k in range(1, 5)]
        tests.append(_result("DYNML-SS316-0005", shifts=(1100, -3000), search_bounds=((800, 1300), (-3100, -2900)),
                             summary=_summary(fbc=0.60, striker_velocity_m_s=25.0)))
        tiers = _tiers(_data(*tests)["tests"][-1])
        keys = ("session_dev_t_mad", "fbc")
        assert {k: tiers[k] for k in keys} == dict.fromkeys(keys, "review")
        assert tiers["striker_velocity_m_s"] == "info"   # the velocity readings are not that precise

    def test_info_tier(self):
        test = _data(_result(summary=_summary(e_gpa=60.0),
                             detection_source={"incident": "default", "transmitted": "default",
                                               "reflected": "default"}))["tests"][0]
        assert _tiers(test) == {"e_over_ref": "info", "detection_source": "info"}
        labels = {f["key"]: f["label"] for f in test["flags"]}
        assert labels == {"e_over_ref": "E vs reference", "detection_source": "Default detection"}

    def test_known_issue_on_the_legacy_transmission_gauge(self):
        data = _data(_result(checks=_checks("PPFPPPPPPPP"),
                             summary=_summary(incident_gauge="StrainGauge_SHPB_001",
                                              transmission_gauge="StrainGauge_SHPB_002")))
        flag = data["tests"][0]["flags"][0]
        assert (flag["key"], flag["tier"], flag["label"], flag["text"]) == (
            "check_3", "known", "Check 3", "check 3: detail 3")
        assert data["tests"][0]["gauges"] == {"incident": "StrainGauge_SHPB_001",
                                              "transmission": "StrainGauge_SHPB_002"}
        assert data["run"]["known_issues"] == [R.KNOWN_ISSUES[0].text]

    @pytest.mark.parametrize("gauges", [
        {"incident_gauge": "StrainGauge_SHPB_003", "transmission_gauge": "StrainGauge_SHPB_005"},
        {"incident_gauge": "StrainGauge_SHPB_002", "transmission_gauge": "StrainGauge_SHPB_001"},  # wrong role
    ])
    def test_another_gauge_leaves_the_check_for_review(self, gauges):
        data = _data(_result(checks=_checks("PPFPPPPPPPP"), summary=_summary(**gauges)))
        assert _tiers(data["tests"][0]) == {"check_3": "review"} and data["run"]["known_issues"] == []

    def test_the_rule_explains_only_its_check(self):
        data = _data(_result(checks=_checks("PFFPPPPPPPP"), summary=_summary(transmission_gauge="StrainGauge_SHPB_002")))
        assert _tiers(data["tests"][0]) == {"check_2": "review", "check_3": "known"}

    def test_known_issue_rules(self):
        rule = R.KnownIssue(3, "transmission", "StrainGauge_SHPB_002", "text")
        assert rule.explains(3, {"transmission": "StrainGauge_SHPB_002"})
        assert not rule.explains(2, {"transmission": "StrainGauge_SHPB_002"})
        assert not rule.explains(3, {"incident": "StrainGauge_SHPB_002", "transmission": None})
        assert set(R.FLAG_TIERS.values()) == {"action", "review", "info"} and R.CHECK_FLAG_TIER == "review"
        assert set(R.FLAG_TIERS) == set(R.FLAG_LABELS)

    def test_non_finite_numbers_become_null(self):
        data = _data(_result(summary=_summary(fbc=float("nan"), e_gpa=float("inf"))))
        assert data["tests"][0]["equilibrium"]["fbc"] is None and data["tests"][0]["results"]["e_gpa"] is None
        json.dumps(data, allow_nan=False)


class TestAnalysisSummaryGauges:
    """The gauges come from the state's gauge mapping, else the conditions (a CURIE or a URI)."""

    @staticmethod
    def _state(mapping, conditions):
        return SimpleNamespace(equipment_form_data=conditions, alignment_form_data={}, equipment_properties={},
                               specimen_data={}, gauge_mapping=mapping, raw_df=None, calculation_results_si={},
                               is_elastic=False, metrics_result=None)

    def test_mapping_then_conditions(self):
        dyn = "https://dynamat.utep.edu/ontology#"
        state = self._state({"incident": dyn + "StrainGauge_SHPB_001"},
                            {dyn + "hasIncidentStrainGauge": dyn + "StrainGauge_SHPB_009",
                             dyn + "hasTransmissionStrainGauge": "dyn:StrainGauge_SHPB_002"})
        out = R.analysis_summary(state, None)
        assert (out["incident_gauge"], out["transmission_gauge"]) == ("StrainGauge_SHPB_001", "StrainGauge_SHPB_002")

    def test_none_known(self):
        out = R.analysis_summary(self._state({}, {}), None)
        assert out["incident_gauge"] is None and out["transmission_gauge"] is None


# ============================================================================
# The page
# ============================================================================

class TestPage:

    def test_the_template_ships_and_loads(self):
        from importlib import resources

        resource = resources.files("dynamat.mechanical.shpb") / "templates" / "run_dashboard.html"
        assert resource.is_file()
        template = R.page_template()
        assert template.count('<script type="application/json" id="run-data">/*__RUN_DATA__*/null</script>') == 1
        pyproject = tomllib.loads((Path(__file__).parents[3] / "pyproject.toml").read_text(encoding="utf-8"))
        assert "mechanical/shpb/templates/*.html" in pyproject["tool"]["setuptools"]["package-data"]["dynamat"]

    def test_injection_cannot_close_the_script_element(self):
        hostile = "</script><script>alert(1)</script>"
        page = R.render_page(_data(_result(ok=False, errors=(hostile,))))
        assert hostile not in page and "<\\/script><script>alert(1)<\\/script>" in page
        assert page.count("</script>") == R.page_template().count("</script>")
        assert _injected(page)["tests"][0]["errors"] == [hostile]

    def test_verdict_storage_is_guarded(self):
        script = R.page_template()
        for access in ("localStorage.getItem", "localStorage.setItem"):
            line = next(ln for ln in script.splitlines() if access in ln)
            assert "try {" in line, line
        assert '["test", "verdict", "T", "R", "source", "flags", "note"]' in script     # the export header

    @pytest.mark.skipif(shutil.which("node") is None, reason="node not on PATH")
    def test_the_inline_script_parses(self, tmp_path):
        script = re.findall(r"<script>(.*?)</script>", R.page_template(), re.S)
        assert len(script) == 1
        path = tmp_path / "dashboard.js"
        path.write_text(script[0], encoding="utf-8")
        done = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


# ============================================================================
# code_sha
# ============================================================================

class TestCodeSha:

    SHA = "0123456789abcdef0123456789abcdef01234567"

    def test_a_checkout(self, tmp_path):
        (tmp_path / ".git" / "refs" / "heads").mkdir(parents=True)
        (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (tmp_path / ".git" / "refs" / "heads" / "main").write_text(self.SHA + "\n", encoding="utf-8")
        (tmp_path / "src").mkdir()
        assert R.code_sha(tmp_path / "src") == self.SHA[:12]

    def test_a_worktree_with_a_packed_ref(self, tmp_path):
        common = tmp_path / "main" / ".git"
        gitdir = common / "worktrees" / "wt"
        gitdir.mkdir(parents=True)
        (gitdir / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
        (gitdir / "commondir").write_text("../..\n", encoding="utf-8")
        (common / "packed-refs").write_text(f"# pack-refs\n{self.SHA} refs/heads/feature\n", encoding="utf-8")
        tree = tmp_path / "wt"
        tree.mkdir()
        (tree / ".git").write_text(f"gitdir: {gitdir}\n", encoding="utf-8")
        assert R.code_sha(tree) == self.SHA[:12]

    def test_a_detached_head(self, tmp_path):
        (tmp_path / ".git").mkdir()
        (tmp_path / ".git" / "HEAD").write_text(self.SHA + "\n", encoding="utf-8")
        assert R.code_sha(tmp_path) == self.SHA[:12]


# ============================================================================
# The response end (dyn:hasResponseEndIndex, 2026-12-10)
# ============================================================================

class TestResponseEnd:
    """The summary reads the response up to the operator's end; the row, CSV and page carry it."""

    @staticmethod
    def _state(end):
        dyn = "https://dynamat.utep.edu/ontology#"
        strain = np.linspace(0.0, 0.3, 3000)
        stress = np.where(strain < 0.005, 200e9 * strain, 1e9 + 1e9 * strain)
        form = {} if end is None else {dyn + "hasResponseEndIndex": end}
        return SimpleNamespace(equipment_form_data={}, alignment_form_data=form, equipment_properties={},
                               specimen_data={}, gauge_mapping={}, raw_df=None, is_elastic=False,
                               metrics_result=None, aligned_pulses={"incident": np.zeros(3000)},
                               calculation_results_si={"strain_1w": strain, "stress_1w": stress})

    def test_the_summary_reads_up_to_the_end(self):
        full, cut = R.analysis_summary(self._state(None), None), R.analysis_summary(self._state(1500), None)
        assert full["response_end"] is None and cut["response_end"] == 1500
        assert full["max_strain"] == pytest.approx(0.3)
        assert cut["max_strain"] == pytest.approx(0.3 * 1499 / 2999)

    def test_row_csv_and_page_carry_it(self):
        data = _data(_result(summary=_summary(response_end=12000)), _result("DYNML-SS316-0002"))
        ends = {t["id"]: t["detection"]["response_end"] for t in data["tests"]}
        assert ends == {"DYNML_SS316_0001_SHPBTest": 12000, "DYNML_SS316_0002_SHPBTest": None}
        assert "response_end" in R.CSV_COLUMNS
        records = R.table_records([R.build_row(_result(summary=_summary(response_end=12000)))])
        assert records[0]["response_end"] == 12000
