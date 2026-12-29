"""Unit tests for dynamat.models.calibration.pinn.assessment.ensemble_assessor.

Pure-data aggregation tests — no torch dependencies, no fixtures
beyond numpy arrays.  Builds synthetic per-seed AssessmentResult
dicts mimicking what ModelAssessor.assess() would have returned, then
runs EnsembleAssessor over them and asserts the median + IQR
aggregation matches hand-computed values.

Validates that:
- Per-test median + IQR computed across seeds for every numeric metric.
- Identifier fields (test_id, specimen_id, n_points, strain_rate_mean)
  copied unchanged from the first contributing seed.
- ``n_seeds`` on each per-test entry tracks the number of seeds that
  contributed a row for that test.
- Summary metrics use median-of-medians (test-balanced) — not
  pooled-sample mean.
- ``per_test_arrays`` keyed two-deep: test_id → seed_idx → bundle.
- NaN values dropped from the median + IQR computation before
  np.percentile is called (np.percentile propagates NaN).
- All-NaN metrics on a given test simply absent from the dict (no
  KeyError consumers; ``EnsembleTestMetrics`` has total=False).
- Empty ``per_seed_assessments`` raises ValueError at construction
  time (catches the degenerate "0 seeds completed" case loudly).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.models.calibration.pinn.assessment.ensemble_assessor import (
    EnsembleAssessor,
    _is_nan,
)


# ============================================================================
# Fixtures — synthetic per-seed AssessmentResult dicts
# ============================================================================

def _seed_row(
    test_id: str,
    *,
    specimen_id: str = "DYNML-A356-0001",
    n_points: int = 1000,
    strain_rate_mean: float = 2500.0,
    rmse: float = 10.0,
    nrmse: float = 0.05,
    ccc: float = 0.95,
    mean_bias: float = -1.0,
    max_abs_error: float = 25.0,
    rho_e: float = 0.1,
    rmse_r: float = 4.0,
    adequacy_ratio: float = 0.4,
    rho_r: float = 0.2,
) -> dict:
    """Build a single per-test metric row matching ModelAssessor's TestMetrics shape."""
    return {
        "test_id": test_id,
        "specimen_id": specimen_id,
        "n_points": n_points,
        "strain_rate_mean": strain_rate_mean,
        "RMSE": rmse,
        "NRMSE": nrmse,
        "CCC": ccc,
        "mean_bias": mean_bias,
        "max_abs_error": max_abs_error,
        "rho_e": rho_e,
        "RMSE_r": rmse_r,
        "adequacy_ratio": adequacy_ratio,
        "rho_r": rho_r,
    }


def _bundle(test_id: str, length: int = 100) -> dict:
    """A minimal PerTestArrays bundle — single-column arrays of the right length.

    Real bundles carry 10 arrays per the RESIDUAL_COLS schema; we
    only ever assert presence + identity through the assessor, so a
    placeholder column is enough.
    """
    return {
        "time": np.linspace(0, 1, length),
        "sigma_obs": np.ones(length) * float(test_id[-1] if test_id[-1].isdigit() else 0),
    }


def _seed_assessment(
    *,
    rows: list[dict],
    arrays: dict[str, dict] | None = None,
) -> dict:
    """Synthesise an AssessmentResult-shaped dict for one ensemble seed."""
    return {
        "per_test": rows,
        "summary": {},  # unused by the assessor
        "per_test_arrays": arrays or {},
    }


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:

    def test_empty_seeds_raises(self):
        with pytest.raises(ValueError, match="at least one"):
            EnsembleAssessor([])

    def test_n_seeds_tracks_input(self):
        a = EnsembleAssessor([_seed_assessment(rows=[])] * 3)
        assert a.n_seeds == 3


# ============================================================================
# Per-test median + IQR
# ============================================================================

class TestPerTestAggregation:

    def test_single_test_three_seeds_median_and_iqr(self):
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rmse=10.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=20.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=30.0)]),
        ]
        result = EnsembleAssessor(assessments).assess()
        assert len(result["per_test"]) == 1
        row = result["per_test"][0]
        assert row["test_id"] == "T1"
        assert row["RMSE_median"] == 20.0
        # Q3 - Q1 for [10, 20, 30] is 25 - 15 = 10.
        assert row["RMSE_iqr"] == 10.0
        assert row["n_seeds"] == 3

    def test_outlier_seed_does_not_skew_median(self):
        """Median robustness — single divergent seed shouldn't move it."""
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rmse=10.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=11.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=12.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=10.5)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=9999.0)]),  # outlier
        ]
        result = EnsembleAssessor(assessments).assess()
        row = result["per_test"][0]
        # Median of [10, 10.5, 11, 12, 9999] = 11.0 — outlier ignored.
        assert row["RMSE_median"] == 11.0

    def test_multiple_metrics_aggregated_independently(self):
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rmse=10.0, ccc=0.9)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=20.0, ccc=0.8)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=30.0, ccc=0.95)]),
        ]
        result = EnsembleAssessor(assessments).assess()
        row = result["per_test"][0]
        assert row["RMSE_median"] == 20.0
        assert row["CCC_median"] == 0.9

    def test_multiple_tests_each_aggregated_separately(self):
        assessments = [
            _seed_assessment(rows=[
                _seed_row("T1", rmse=10.0),
                _seed_row("T2", rmse=100.0),
            ]),
            _seed_assessment(rows=[
                _seed_row("T1", rmse=20.0),
                _seed_row("T2", rmse=200.0),
            ]),
        ]
        result = EnsembleAssessor(assessments).assess()
        by_id = {r["test_id"]: r for r in result["per_test"]}
        assert by_id["T1"]["RMSE_median"] == 15.0
        assert by_id["T2"]["RMSE_median"] == 150.0

    def test_identifier_fields_copied_from_first_seed(self):
        assessments = [
            _seed_assessment(rows=[_seed_row(
                "T1", specimen_id="SPEC-001", n_points=500,
                strain_rate_mean=3000.0,
            )]),
            _seed_assessment(rows=[_seed_row(
                "T1", specimen_id="SPEC-001", n_points=500,
                strain_rate_mean=3000.0, rmse=99.0,
            )]),
        ]
        result = EnsembleAssessor(assessments).assess()
        row = result["per_test"][0]
        assert row["specimen_id"] == "SPEC-001"
        assert row["n_points"] == 500
        assert row["strain_rate_mean"] == 3000.0


# ============================================================================
# NaN handling
# ============================================================================

class TestNanHandling:

    def test_nan_value_dropped_from_aggregation(self):
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rmse=10.0)]),
            _seed_assessment(rows=[_seed_row("T1", rmse=float("nan"))]),
            _seed_assessment(rows=[_seed_row("T1", rmse=30.0)]),
        ]
        result = EnsembleAssessor(assessments).assess()
        row = result["per_test"][0]
        # Median of [10, 30] (NaN dropped) = 20.
        assert row["RMSE_median"] == 20.0

    def test_all_nan_metric_omitted_from_dict(self):
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rho_r=float("nan"))]),
            _seed_assessment(rows=[_seed_row("T1", rho_r=float("nan"))]),
        ]
        result = EnsembleAssessor(assessments).assess()
        row = result["per_test"][0]
        # rho_r_median absent — total=False allows missing keys.
        assert "rho_r_median" not in row
        assert "rho_r_iqr" not in row
        # Other metrics still present.
        assert "RMSE_median" in row

    def test_none_value_dropped_from_aggregation(self):
        rows1 = [_seed_row("T1", rmse=10.0)]
        rows2 = [_seed_row("T1", rmse=20.0)]
        # Hand-edit a None in one seed.
        rows2[0]["RMSE"] = None  # type: ignore[assignment]
        result = EnsembleAssessor([
            _seed_assessment(rows=rows1),
            _seed_assessment(rows=rows2),
        ]).assess()
        row = result["per_test"][0]
        assert row["RMSE_median"] == 10.0


# ============================================================================
# Summary aggregation — median-of-medians (test-balanced)
# ============================================================================

class TestSummary:

    def test_summary_is_median_of_per_test_medians(self):
        # Three tests with seed-medians 10, 20, 30 → summary median = 20.
        assessments = [
            _seed_assessment(rows=[
                _seed_row("T1", rmse=9.0),
                _seed_row("T2", rmse=19.0),
                _seed_row("T3", rmse=29.0),
            ]),
            _seed_assessment(rows=[
                _seed_row("T1", rmse=11.0),
                _seed_row("T2", rmse=21.0),
                _seed_row("T3", rmse=31.0),
            ]),
        ]
        result = EnsembleAssessor(assessments).assess()
        # Per-test medians: T1=10, T2=20, T3=30 → summary median 20.
        assert result["summary"]["RMSE_median"] == 20.0

    def test_summary_includes_n_tests_and_n_seeds(self):
        assessments = [
            _seed_assessment(rows=[_seed_row("T1"), _seed_row("T2")]),
            _seed_assessment(rows=[_seed_row("T1"), _seed_row("T2")]),
            _seed_assessment(rows=[_seed_row("T1"), _seed_row("T2")]),
        ]
        result = EnsembleAssessor(assessments).assess()
        assert result["summary"]["n_tests"] == 2
        assert result["summary"]["n_seeds"] == 3

    def test_summary_all_missing_metric_is_none(self):
        """When every test has NaN for a metric, summary keys are None."""
        assessments = [
            _seed_assessment(rows=[_seed_row("T1", rho_r=float("nan"))]),
            _seed_assessment(rows=[_seed_row("T1", rho_r=float("nan"))]),
        ]
        result = EnsembleAssessor(assessments).assess()
        assert result["summary"]["rho_r_median"] is None
        assert result["summary"]["rho_r_iqr"] is None


# ============================================================================
# per_test_arrays — two-deep keying for Page 6 overlay
# ============================================================================

class TestPerTestArrays:

    def test_arrays_keyed_test_then_seed(self):
        b00 = _bundle("T1")
        b10 = _bundle("T1")
        b01 = _bundle("T2")
        assessments = [
            _seed_assessment(
                rows=[_seed_row("T1"), _seed_row("T2")],
                arrays={"T1": b00, "T2": b01},
            ),
            _seed_assessment(
                rows=[_seed_row("T1")],
                arrays={"T1": b10},
            ),
        ]
        result = EnsembleAssessor(assessments).assess()
        per_arrays = result["per_test_arrays"]
        assert set(per_arrays.keys()) == {"T1", "T2"}
        # Seed indices preserve ensemble order.
        assert set(per_arrays["T1"].keys()) == {0, 1}
        assert set(per_arrays["T2"].keys()) == {0}
        # Bundle identity preserved (no copy).
        assert per_arrays["T1"][0] is b00
        assert per_arrays["T1"][1] is b10

    def test_out_of_window_nan_survives_the_rekey(self):
        """The assessor's NaN contract reaches Page 6 through the ensemble.

        :class:`EnsembleAssessor` re-keys the per-seed bundles two-deep
        without rebuilding them, so the out-of-window NaN that
        :meth:`ModelAssessor.assess` writes into ``sigma_nn`` must
        arrive intact — otherwise an ensemble overlay would show the
        4594.8 MPa unloading plateau a single-seed one no longer does.
        """
        import numpy as np

        bundle = _bundle("T1")
        bundle["sigma_nn"] = np.array([500.0, 500.0, np.nan])
        bundle["in_window"] = np.array([1, 1, 0])
        result = EnsembleAssessor([
            _seed_assessment(rows=[_seed_row("T1")], arrays={"T1": bundle}),
        ]).assess()
        got = result["per_test_arrays"]["T1"][0]["sigma_nn"]
        assert np.isnan(got[2])
        assert np.isfinite(got[:2]).all()

    def test_missing_arrays_section_yields_empty(self):
        """Per-seed assessment with no per_test_arrays → empty inner dicts."""
        assessments = [
            _seed_assessment(rows=[_seed_row("T1")]),  # no arrays kw
            _seed_assessment(rows=[_seed_row("T1")]),
        ]
        result = EnsembleAssessor(assessments).assess()
        assert result["per_test_arrays"] == {}


# ============================================================================
# _is_nan helper
# ============================================================================

class TestIsNan:

    def test_float_nan_returns_true(self):
        assert _is_nan(float("nan")) is True

    def test_finite_float_returns_false(self):
        assert _is_nan(1.0) is False
        assert _is_nan(0.0) is False
        assert _is_nan(-1.5) is False

    def test_string_returns_false(self):
        # _is_nan must be safe to call on identifier fields that
        # might sneak through; np.isnan raises on strings.
        assert _is_nan("T1") is False  # type: ignore[arg-type]

    def test_none_returns_false(self):
        assert _is_nan(None) is False  # type: ignore[arg-type]

    def test_inf_returns_false(self):
        """Infinity is finite-extreme but not NaN — keep it."""
        assert _is_nan(math.inf) is False
        assert _is_nan(-math.inf) is False


# ============================================================================
# The validation set (H34)
# ============================================================================

class TestValidationSet:
    """Each seed's held-out rows are aggregated the same way, kept apart."""

    @staticmethod
    def _seeds(held_rmse=(30.0, 40.0, 50.0)):
        return [
            {**_seed_assessment(rows=[_seed_row("T1", rmse=10.0)]),
             "validation_per_test": [_seed_row("V1", rmse=r)],
             "validation_per_test_arrays": {"V1": _bundle("V1")}}
            for r in held_rmse
        ]

    def test_held_out_rows_aggregate_apart(self):
        result = EnsembleAssessor(self._seeds()).assess()
        assert [r["test_id"] for r in result["per_test"]] == ["T1"]
        assert [r["test_id"] for r in result["validation_per_test"]] == ["V1"]
        row = result["validation_per_test"][0]
        assert row["RMSE_median"] == pytest.approx(40.0)
        assert row["RMSE_iqr"] == pytest.approx(10.0)
        assert row["n_seeds"] == 3

    def test_validation_summary(self):
        result = EnsembleAssessor(self._seeds()).assess()
        assert result["validation_summary"]["RMSE_median"] == pytest.approx(40.0)
        assert result["validation_summary"]["n_tests"] == 1
        assert result["summary"]["RMSE_median"] == pytest.approx(10.0)

    def test_validation_arrays_keyed_by_seed(self):
        result = EnsembleAssessor(self._seeds()).assess()
        assert set(result["validation_per_test_arrays"]["V1"]) == {0, 1, 2}
        assert "V1" not in result["per_test_arrays"]

    def test_only_the_tests_every_seed_held_out(self):
        # Leave-bucket-out members: seed 1 trained on V2, seed 2 on V3.
        held = (("V1", "V2"), ("V1",), ("V1", "V3"))
        seeds = [
            {**_seed_assessment(rows=[_seed_row("T1")]),
             "validation_per_test": [_seed_row(t) for t in tests],
             "validation_per_test_arrays": {t: _bundle(t) for t in tests}}
            for tests in held
        ]
        result = EnsembleAssessor(seeds).assess()
        assert [r["test_id"] for r in result["validation_per_test"]] == ["V1"]
        assert set(result["validation_per_test_arrays"]) == {"V1"}
        assert result["validation_summary"]["n_tests"] == 1

    def test_a_seed_that_held_none_out_empties_the_set(self):
        seeds = self._seeds()[:2] + [_seed_assessment(rows=[_seed_row("T1")])]
        result = EnsembleAssessor(seeds).assess()
        assert result["validation_per_test"] == []
        assert result["validation_summary"] is None

    def test_no_seed_held_out_gives_none(self):
        result = EnsembleAssessor([_seed_assessment(rows=[_seed_row("T1")])]).assess()
        assert result["validation_per_test"] == []
        assert result["validation_summary"] is None
