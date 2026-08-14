"""Tests for dynamat.models.calibration.fit.assessment.diagnostics.

Post-fit assessment: per-test fit-quality metrics + median/IQR
aggregation + DQV metric list for the writer.  Tier-C C of the doc
pass split compute from IO so ``assess_fit`` is pure (no file
emission); ``write_assessment_csvs`` is the explicit follow-up that
emits the CSV artefacts.

Validates that:
- ``assess_fit`` returns a ``DiagnosticsResult`` with the documented
  three attributes: ``per_test`` / ``summary`` / ``dqv_metrics``.
- Per-test rows expose the six fit-quality metrics + identifying
  columns (test_id, specimen_id, n_points, strain_rate_mean).
- The science-window mask (``w_point > 0``) is applied — points with
  zero weight are excluded from the metric computation.
- Empty-mask fallback: if every w_point is zero, the function falls
  back to the full array so the metric computation still runs (no
  empty-array NaNs).
- ``_aggregate`` produces ``{metric}_median`` + ``{metric}_iqr``
  scalars across tests.
- ``_build_dqv_metrics`` maps each documented summary key to its
  ``dyn:Metric_*`` URI; missing keys are skipped (not emitted).
- ``write_assessment_csvs`` produces ``per_test_metrics.csv`` +
  ``material_summary.csv`` + per-test residual CSVs under
  ``<output_dir>/assessment/`` + ``<output_dir>/assessment/residuals/``.
- Per-test residual CSV columns match the documented header
  (``time, strain, strain_rate, T_star, sigma_obs, sigma_model,
  residual, in_window``).
- ``edot_ref`` defaults to 1.0 when absent on the dataset.
- Both entry points are **model-agnostic**: they predict through
  ``model.stress_np`` over ``model.param_names``, resolving the model
  from the explicit argument, then ``dataset.model``, then Johnson-Cook
  — so a Zerilli-Armstrong fit assesses instead of dying on
  ``KeyError: 'A'``.
- The scalar context carries ``T_room`` / ``T_melt`` as well as
  ``edot_ref``, which ZA requires and JC ignores.
"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from dynamat.models.calibration.fit.assessment.diagnostics import (
    DiagnosticsResult,
    _aggregate,
    _build_dqv_metrics,
    _DQV_METRIC_MAP,
    assess_fit,
    write_assessment_csvs,
)
from dynamat.models.calibration.fit.core.jc_model import jc_stress
from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ZERILLI_ARMSTRONG_FCC,
    context_from_dataset,
)
# Renamed on import: pytest collects module-level classes named ``Test*``.
# Same idiom as tests/models/calibration/pinn/core/test_warm_start.py.
from dynamat.ontology.query.calibration_experiment_loader import (
    TestData as CalibTestData,
)


def _make_test_node(
    test_id, specimen_id="S1",
    strain=None, strain_rate=None, T_star=None, stress=None,
    w_point=None, w_test=1.0, time=None,
):
    """Build a real :class:`TestData` rather than a namespace double.

    ``assess_fit`` reduces over ``TestData.assessment_mask``, which is a
    live property derived from the assessment bounds and ``w_point``.
    A double carrying a *precomputed* mask silently goes stale the
    moment a test reassigns ``w_point`` (several below do exactly that),
    re-widening the window and quietly passing.  Using the real
    dataclass keeps the double honest by construction.
    """
    strain = np.asarray(strain, dtype=float)
    return CalibTestData(
        test_uri=f"dyn:{test_id}",
        specimen_uri=f"dyn:{specimen_id}",
        test_id=test_id,
        specimen_id=specimen_id,
        time=(np.arange(len(strain), dtype=float) if time is None
              else np.asarray(time, dtype=float)),
        stress=np.asarray(stress, dtype=float),
        strain=strain,
        strain_rate=np.asarray(strain_rate, dtype=float),
        T_star=np.asarray(T_star, dtype=float),
        w_point=(np.ones_like(strain) if w_point is None
                 else np.asarray(w_point, dtype=float)),
        w_test=float(w_test),
    )


def _make_dataset(tests, edot_ref=None):
    ds = SimpleNamespace(tests=tests)
    if edot_ref is not None:
        ds.edot_ref = edot_ref
    return ds


_THETA = {"A": 200.0, "B": 100.0, "n": 0.3, "C": 0.014, "m": 1.0}


def _make_perfect_test(test_id="T1"):
    """Build a test where the synthetic stress matches _THETA exactly,
    so the metric computation returns near-zero residuals."""
    eps = np.linspace(0.01, 0.30, 50)
    edot = np.full_like(eps, 100.0)
    T_star = np.full_like(eps, 0.05)
    params_arr = np.array([_THETA[p] for p in ("A", "B", "n", "C", "m")])
    sigma = jc_stress(params_arr, eps, edot, T_star, 1.0)
    return _make_test_node(
        test_id, strain=eps, strain_rate=edot, T_star=T_star, stress=sigma,
    )


# ============================================================================
# DiagnosticsResult shape
# ============================================================================

class TestDiagnosticsResultShape:

    def test_dataclass_exposes_documented_attributes(self):
        ds = _make_dataset([_make_perfect_test()])
        r = assess_fit(_THETA, ds)
        assert isinstance(r, DiagnosticsResult)
        for attr in ("per_test", "summary", "dqv_metrics"):
            assert hasattr(r, attr)

    def test_per_test_rows_count_matches_tests(self):
        ds = _make_dataset([
            _make_perfect_test("T1"),
            _make_perfect_test("T2"),
            _make_perfect_test("T3"),
        ])
        r = assess_fit(_THETA, ds)
        assert len(r.per_test) == 3


# ============================================================================
# Per-test rows
# ============================================================================

class TestPerTestRows:

    def test_row_carries_documented_identifying_columns(self):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        row = r.per_test[0]
        for col in ("test_id", "specimen_id", "n_points", "strain_rate_mean"):
            assert col in row

    def test_row_carries_six_fit_quality_metrics(self):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        row = r.per_test[0]
        for col in ("RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error", "rho_e"):
            assert col in row

    def test_perfect_fit_has_near_zero_rmse(self):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)

    def test_perfect_fit_has_ccc_near_one(self):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        # Lin's CCC = 1.0 for identical predictions and observations.
        assert r.per_test[0]["CCC"] == pytest.approx(1.0, abs=1e-6)

    def test_n_points_reflects_masked_count(self):
        # Set w_point to zero on the first half -> excluded by science window.
        test = _make_perfect_test("T1")
        w = np.ones_like(test.w_point)
        w[:25] = 0.0
        test.w_point = w
        ds = _make_dataset([test])
        r = assess_fit(_THETA, ds)
        # 25 points remain after masking.
        assert r.per_test[0]["n_points"] == 25


# ============================================================================
# Science-window masking
# ============================================================================

class TestScienceWindowMask:

    def test_zero_weight_points_excluded(self):
        # Inject deliberately-wrong stress on the masked-out half.
        test = _make_perfect_test("T1")
        w = np.ones_like(test.w_point)
        w[:25] = 0.0
        # Wreck the first 25 stress values; they should NOT contribute.
        test.stress[:25] = 1e6
        test.w_point = w
        ds = _make_dataset([test])
        r = assess_fit(_THETA, ds)
        # RMSE should still be near zero because the wrecked points
        # are excluded by the mask.
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)

    def test_all_zero_weight_falls_back_to_full_array(self):
        # Documented: if not np.any(mask), mask = ones (full array).
        # The fallback should never produce NaNs from empty arrays.
        test = _make_perfect_test("T1")
        test.w_point = np.zeros_like(test.w_point)
        ds = _make_dataset([test])
        r = assess_fit(_THETA, ds)
        # All 50 points used (fallback path).
        assert r.per_test[0]["n_points"] == 50
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)


# ============================================================================
# _aggregate
# ============================================================================

class TestAggregate:

    def test_empty_per_test_returns_none_for_each_metric(self):
        summary = _aggregate([])
        for key in ("RMSE", "NRMSE", "CCC", "mean_bias", "max_abs_error", "rho_e"):
            assert summary[f"{key}_median"] is None
            assert summary[f"{key}_iqr"] is None
        assert summary["n_tests"] == 0

    def test_median_and_iqr_computed_across_tests(self):
        per_test = [
            {"RMSE": 1.0, "NRMSE": 0.1, "CCC": 0.99, "mean_bias": 0.0,
             "max_abs_error": 1.0, "rho_e": 0.0},
            {"RMSE": 2.0, "NRMSE": 0.2, "CCC": 0.95, "mean_bias": 0.1,
             "max_abs_error": 2.0, "rho_e": 0.1},
            {"RMSE": 3.0, "NRMSE": 0.3, "CCC": 0.90, "mean_bias": 0.2,
             "max_abs_error": 3.0, "rho_e": 0.2},
        ]
        summary = _aggregate(per_test)
        assert summary["RMSE_median"] == pytest.approx(2.0, rel=1e-9)
        assert summary["NRMSE_median"] == pytest.approx(0.2, rel=1e-9)
        # IQR = p75 - p25 = 2.5 - 1.5 = 1.0 for RMSE.
        assert summary["RMSE_iqr"] == pytest.approx(1.0, rel=1e-9)
        assert summary["n_tests"] == 3


# ============================================================================
# _build_dqv_metrics + _DQV_METRIC_MAP
# ============================================================================

class TestBuildDqvMetrics:

    def test_dqv_metric_map_six_entries(self):
        # Six documented metrics: RMSE / NRMSE / CCC / mean_bias /
        # max_abs_error / rho_e.
        assert len(_DQV_METRIC_MAP) == 6

    def test_each_entry_maps_to_dyn_uri(self):
        for key, uri in _DQV_METRIC_MAP:
            assert key.endswith("_median")
            assert uri.startswith("dyn:")

    def test_only_present_keys_emitted(self):
        summary = {
            "RMSE_median": 1.5,
            "NRMSE_median": None,  # Missing -> not emitted.
            "CCC_median": 0.99,
        }
        metrics = _build_dqv_metrics(summary)
        uris = {m["metric_uri"] for m in metrics}
        assert "dyn:RMSEMetric" in uris
        assert "dyn:CCCMetric" in uris
        assert "dyn:NRMSEMetric" not in uris  # None value skipped.

    def test_each_emitted_metric_has_metric_uri_and_value(self):
        summary = {"RMSE_median": 1.5}
        metrics = _build_dqv_metrics(summary)
        assert len(metrics) == 1
        assert metrics[0]["metric_uri"] == "dyn:RMSEMetric"
        assert metrics[0]["value"] == 1.5


# ============================================================================
# write_assessment_csvs
# ============================================================================

class TestWriteAssessmentCsvs:

    def test_creates_assessment_subdir(self, tmp_path):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        assert (tmp_path / "assessment").is_dir()

    def test_creates_residuals_subdir(self, tmp_path):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        assert (tmp_path / "assessment" / "residuals").is_dir()

    def test_per_test_metrics_csv_written(self, tmp_path):
        ds = _make_dataset([_make_perfect_test("T1"), _make_perfect_test("T2")])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        path = tmp_path / "assessment" / "per_test_metrics.csv"
        assert path.exists()
        # CSV has header + N data rows.
        rows = list(csv.DictReader(path.open()))
        assert len(rows) == 2
        assert "RMSE" in rows[0]
        assert "test_id" in rows[0]

    def test_material_summary_csv_written(self, tmp_path):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        path = tmp_path / "assessment" / "material_summary.csv"
        assert path.exists()
        rows = list(csv.DictReader(path.open()))
        assert len(rows) == 1
        assert "RMSE_median" in rows[0]

    def test_per_test_residual_csv_columns_match_documented_header(self, tmp_path):
        ds = _make_dataset([_make_perfect_test("T1")])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        path = tmp_path / "assessment" / "residuals" / "T1_residual.csv"
        assert path.exists()
        with path.open() as f:
            header = next(csv.reader(f))
        assert header == [
            "time", "strain", "strain_rate", "T_star",
            "sigma_obs", "sigma_model", "residual", "in_window",
        ]

    def test_test_id_dashes_replaced_with_underscores_in_filename(self, tmp_path):
        # Source replaces "-" and spaces with "_" for filesystem safety.
        test = _make_perfect_test("T-A 1")
        ds = _make_dataset([test])
        r = assess_fit(_THETA, ds)
        write_assessment_csvs(r, _THETA, ds, tmp_path)
        assert (tmp_path / "assessment" / "residuals" / "T_A_1_residual.csv").exists()


# ============================================================================
# edot_ref propagation
# ============================================================================

class TestEdotRefPropagation:

    def test_absent_attribute_defaults_to_one(self):
        # No edot_ref attribute -> the assess function uses 1.0.
        # The synthetic perfect-fit fixture uses eps_dot_0=1.0 as well,
        # so RMSE should still be ~0.
        ds = _make_dataset([_make_perfect_test("T1")])
        # Make absolutely sure no edot_ref attr is present.
        assert not hasattr(ds, "edot_ref")
        r = assess_fit(_THETA, ds)
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)


# ============================================================================
# Model agnosticism
# ============================================================================

_ZA_MODEL = ZERILLI_ARMSTRONG_FCC
# FCC: sigma = C1 + (C2*eps**m * exp[(-C3 + C4*ln(edot*))*T] + C5) * mu.
# `m` is the STRAIN exponent (not JC's thermal one), so it must stay ~0.5 --
# a large m drives eps**m to zero and flattens sigma to C1 + C5, which would
# make every assertion below pass against a constant.
_ZA_THETA = {
    "C1": 150.0, "C2": 1500.0, "C3": 0.003,
    "C4": 0.0002, "C5": 20.0, "m": 0.5,
}
# ZA reconstructs absolute T from T_room/T_melt and raises without T_melt,
# so a ZA dataset must carry both -- see ModelContext / context_from_dataset.
_ZA_DATASET_FIELDS = {"edot_ref": 1.0, "T_room": 293.0, "melting_point": 1700.0}


def _make_za_test(test_id="Z1"):
    """A test whose stress is ZA-exact at ``_ZA_THETA`` (residual ~0)."""
    eps = np.linspace(0.01, 0.30, 50)
    edot = np.full_like(eps, 500.0)
    T_star = np.full_like(eps, 0.05)
    ctx = context_from_dataset(SimpleNamespace(**_ZA_DATASET_FIELDS))
    sigma = _ZA_MODEL.stress_np(_ZA_THETA, eps, edot, T_star, ctx)
    return _make_test_node(
        test_id, strain=eps, strain_rate=edot, T_star=T_star, stress=sigma,
    )


def _make_za_dataset(tests=None):
    ds = SimpleNamespace(tests=tests or [_make_za_test()], model=_ZA_MODEL)
    for name, value in _ZA_DATASET_FIELDS.items():
        setattr(ds, name, value)
    return ds


class TestModelAgnosticAssessment:
    """``assess_fit`` predicts through ``model.stress_np``, not JC.

    Regression pin: both entry points used to build the JC five-vector
    ``[A, B, n, C, m]`` unconditionally, so a Zerilli-Armstrong fit --
    which ``fit_parameters`` already supported -- converged and then died
    with ``KeyError: 'A'`` in assessment, before the run could be saved.
    """

    def test_za_params_assess_without_jc_keys(self):
        ds = _make_za_dataset()
        r = assess_fit(_ZA_THETA, ds)
        assert r.summary["n_tests"] == 1
        # ZA-exact synthetic data -> the ZA backend reproduces it exactly.
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)
        assert r.per_test[0]["CCC"] == pytest.approx(1.0, abs=1e-9)

    def test_model_resolved_from_dataset_when_not_passed(self):
        # dataset.model carries the resolved ConstitutiveModel; the
        # 2-arg call (the wizard's) must honour it.
        ds = _make_za_dataset()
        assert assess_fit(_ZA_THETA, ds).per_test[0]["RMSE"] == pytest.approx(
            assess_fit(_ZA_THETA, ds, model=_ZA_MODEL).per_test[0]["RMSE"]
        )

    def test_explicit_model_argument_overrides_dataset(self):
        ds = _make_za_dataset()
        ds.model = JOHNSON_COOK          # deliberately wrong on the dataset
        r = assess_fit(_ZA_THETA, ds, model=_ZA_MODEL)
        assert r.per_test[0]["RMSE"] == pytest.approx(0.0, abs=1e-6)

    def test_dataset_without_model_falls_back_to_johnson_cook(self):
        # Pre-registry doubles (and any dataset built before dataset.model
        # existed) must keep assessing as Johnson-Cook.
        ds = _make_dataset([_make_perfect_test("T1")])
        assert not hasattr(ds, "model")
        assert assess_fit(_THETA, ds).per_test[0]["RMSE"] == pytest.approx(
            0.0, abs=1e-6
        )

    def test_params_missing_a_model_parameter_raises_keyerror(self):
        # A params/model mismatch is a wiring bug, not something to
        # paper over by evaluating a partial parameter set.
        ds = _make_za_dataset()
        with pytest.raises(KeyError, match="C1"):
            assess_fit(_THETA, ds)          # JC params, ZA dataset

    def test_za_residual_csvs_use_the_za_backend(self, tmp_path):
        ds = _make_za_dataset([_make_za_test("Z1")])
        r = assess_fit(_ZA_THETA, ds)
        write_assessment_csvs(r, _ZA_THETA, ds, tmp_path)
        path = tmp_path / "assessment" / "residuals" / "Z1_residual.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        assert rows
        # sigma_model must reproduce sigma_obs -- if the writer had fallen
        # back to JC it could not, since JC has no C1..C5.
        for row in rows:
            assert float(row["sigma_model"]) == pytest.approx(
                float(row["sigma_obs"]), rel=1e-9
            )


class TestZerilliContextPropagation:
    """T_room / T_melt reach the backend, not just edot_ref.

    ZA raises when ``ctx.T_melt`` is unset, so an assessment that built
    ``ModelContext(edot_ref=...)`` alone would fail on every ZA dataset.
    """

    def test_melting_point_absent_raises_from_the_za_backend(self):
        ds = _make_za_dataset()
        del ds.melting_point
        with pytest.raises(ValueError, match="T_melt"):
            assess_fit(_ZA_THETA, ds)

    def test_t_room_reaches_the_backend(self):
        # Same params, different T_room -> different predicted stress,
        # which proves T_room is not being defaulted away.
        ds_a = _make_za_dataset()
        ds_b = _make_za_dataset()
        ds_b.T_room = 400.0
        rmse_a = assess_fit(_ZA_THETA, ds_a).per_test[0]["RMSE"]
        rmse_b = assess_fit(_ZA_THETA, ds_b).per_test[0]["RMSE"]
        assert rmse_a == pytest.approx(0.0, abs=1e-6)
        assert rmse_b > 1.0
