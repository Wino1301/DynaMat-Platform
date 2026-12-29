"""Tests for models.calibration.pinn.assessment.model_assessor.

The assessor had no direct unit tests, which is how the defect these
pin survived to 2026-08-07: :meth:`ModelAssessor.assess` ran its
forward pass over the **full** trace and stored the result in
``per_test_arrays["sigma_nn"]``, so every out-of-window sample carried
a fabricated prediction.

Out of window is not merely unsupervised, it is outside the model's
domain of *definition*.  An SHPB trace ends at constant strain with the
strain rate decayed to zero; ``_normalize_inputs`` clamps that to 1 /s,
which on the SS316 campaign (rate box ``[964.7, 4743.5]`` /s) is
``x = -4.31`` — 4.3 axis widths below the box, where the ``f_rate``
branch folds.  Test ``DYNML_SS316_0009`` on run 001 plotted a flat
4594.8 MPa there against a peak observed stress of 1070.9, and the
Residual Overlay page autoscaled to it.  Masking to the window drops
``nanmax`` to 1158.5 MPa.

Validates that:
- The four model-derived columns are NaN exactly out of window and
  finite exactly in it, while the measured columns stay finite
  everywhere and every array keeps the full trace length.
- The network and the constitutive layer are **never evaluated**
  outside the window — the strongest form of the contract, since a
  prediction that is never computed cannot leak.
- No reported metric moved: they already reduced over the masked
  slice, so masking the arrays must leave every number identical.
- A test with no loading window degrades to all-points and produces no
  NaN.
- The residual CSV keeps one row per sample with ``nan`` in the four
  model columns out of window.
"""

from __future__ import annotations

import csv

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.assessment.model_assessor import (  # noqa: E402
    ModelAssessor,
    _scatter,
)
from dynamat.models.calibration.pinn.assessment.surface_gate import (  # noqa: E402
    JC_SURFACE_PROFILE,
    ZA_SURFACE_PROFILE,
)
from dynamat.models.constitutive.johnson_cook import JOHNSON_COOK  # noqa: E402
from dynamat.models.constitutive.zerilli_armstrong import (  # noqa: E402
    ZERILLI_ARMSTRONG_FCC,
)
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

#: Columns whose values the models produce.  Undefined out of window.
_MODEL_COLS = (
    "sigma_nn", "sigma_model", "residual_data", "residual_adequacy",
)

#: Columns measured in the lab.  Defined for every sample.
_MEASURED_COLS = (
    "time", "strain", "strain_rate", "T_star", "sigma_obs",
)

#: Stress the stub network returns for any in-window point.
_IN_WINDOW_SIGMA = 500.0

#: Stress it returns below the rate floor.  Deliberately enormous: if a
#: single out-of-window sample reached a metric, RMSE would explode and
#: the "no reported number moved" assertions would fail loudly rather
#: than drift.
_OUT_OF_BOX_SIGMA = 1.0e6

#: Rate below which the stub pretends to be off its input axis.
_RATE_FLOOR = 100.0


class _RecordingModel:
    """Stub network / layer that logs every rate it is asked about.

    Returns a constant in-window value and an absurd one below
    :data:`_RATE_FLOOR`, mimicking a branch evaluated off its ``[0, 1]``
    axis.
    """

    def __init__(self, offset: float = 0.0):
        self.offset = offset
        self.seen_rates: list[np.ndarray] = []

    def eval(self):
        return self

    def __call__(self, eps, edot, Tstar):
        rates = edot.detach().cpu().numpy()
        self.seen_rates.append(rates)
        out = np.where(
            np.abs(rates) < _RATE_FLOOR, _OUT_OF_BOX_SIGMA,
            _IN_WINDOW_SIGMA + self.offset,
        )
        return torch.tensor(out, dtype=torch.float32)


def _make_test(test_id="T1", n=40, window=(5, 25), tail_rate=0.0):
    """Trace with a deliberate out-of-window tail at collapsing rate.

    Outside ``window`` the strain is pinned at its window-end value and
    the rate drops to ``tail_rate`` — the shape of a real SHPB
    unloading tail, which is what drove the network off its axis.
    """
    lo, hi = window
    strain = np.linspace(0.01, 0.30, n)
    strain[hi:] = strain[hi - 1]
    rate = np.full(n, 2000.0)
    rate[:lo] = tail_rate
    rate[hi:] = tail_rate
    w = np.zeros(n)
    w[lo:hi] = 1.0
    return CalibTestData(
        test_uri=f"u/{test_id}", specimen_uri=f"u/s/{test_id}",
        test_id=test_id, specimen_id=f"S-{test_id}",
        time=np.linspace(0.0, 1e-4, n),
        stress=np.linspace(100.0, 600.0, n),
        strain=strain, strain_rate=rate,
        T_star=np.linspace(0.0, 0.05, n),
        w_point=w,
        loading_start=lo, loading_end=hi,
        assessment_start=lo, assessment_end=hi,
        w_test=1.0,
    )


def _dataset(*tests):
    return type("_DS", (), {"tests": list(tests), "elastic_modulus": None})()


@pytest.fixture
def assessed(tmp_path):
    """One assessed run over a 40-point trace with a 20-point window."""
    net, layer = _RecordingModel(), _RecordingModel(offset=25.0)
    test = _make_test()
    result = ModelAssessor(
        net, layer, _dataset(test), tmp_path, "cpu", write_residuals=True,
    ).assess()
    return result, result["per_test_arrays"]["T1"], net, layer, test


# ----------------------------------------------------------------------
# _scatter
# ----------------------------------------------------------------------

class TestScatter:

    def test_places_values_and_fills_nan(self):
        mask = np.array([False, True, True, False])
        out = _scatter(np.array([7.0, 8.0]), mask, 4)
        assert np.isnan(out[0]) and np.isnan(out[3])
        assert out[1] == 7.0 and out[2] == 8.0

    def test_returns_full_length_float_array(self):
        out = _scatter(np.array([1.0]), np.array([True, False, False]), 3)
        assert out.shape == (3,)
        assert out.dtype == float

    def test_all_true_mask_leaves_no_nan(self):
        out = _scatter(np.array([1.0, 2.0]), np.array([True, True]), 2)
        assert np.isfinite(out).all()


# ----------------------------------------------------------------------
# The NaN contract
# ----------------------------------------------------------------------

class TestWindowMasking:

    def test_model_columns_are_nan_exactly_out_of_window(self, assessed):
        _result, arrays, _net, _layer, _test = assessed
        inw = arrays["in_window"].astype(bool)
        for col in _MODEL_COLS:
            v = arrays[col]
            assert np.isfinite(v[inw]).all(), f"{col} has NaN inside the window"
            assert np.isnan(v[~inw]).all(), f"{col} is finite outside the window"

    def test_measured_columns_stay_finite_everywhere(self, assessed):
        _result, arrays, _net, _layer, _test = assessed
        for col in _MEASURED_COLS:
            assert np.isfinite(arrays[col]).all(), col

    def test_every_array_keeps_the_full_trace_length(self, assessed):
        """The row-per-sample contract with RESIDUAL_COLS is unchanged."""
        _result, arrays, _net, _layer, test = assessed
        n = len(test.stress)
        for col in (*_MEASURED_COLS, *_MODEL_COLS, "in_window"):
            assert len(arrays[col]) == n, col

    def test_in_window_stays_a_0_1_flag(self, assessed):
        _result, arrays, _net, _layer, _test = assessed
        assert set(np.unique(arrays["in_window"])) <= {0, 1}
        assert arrays["in_window"].sum() == 20

    def test_bundle_covers_exactly_residual_cols(self, assessed):
        _result, arrays, _net, _layer, _test = assessed
        assert set(arrays) == set(ModelAssessor.RESIDUAL_COLS)


class TestModelsAreNeverAskedOutOfWindow:
    """The strongest form: a prediction never computed cannot leak."""

    def test_network_sees_only_windowed_points(self, assessed):
        _result, arrays, net, _layer, _test = assessed
        seen = np.concatenate(net.seen_rates)
        assert len(seen) == int(arrays["in_window"].sum())

    def test_layer_sees_only_windowed_points(self, assessed):
        _result, arrays, _net, layer, _test = assessed
        seen = np.concatenate(layer.seen_rates)
        assert len(seen) == int(arrays["in_window"].sum())

    def test_no_sub_floor_rate_is_ever_queried(self, assessed):
        """Nothing below the stub's axis floor reaches either model."""
        _result, _arrays, net, layer, _test = assessed
        for model in (net, layer):
            seen = np.abs(np.concatenate(model.seen_rates))
            assert (seen >= _RATE_FLOOR).all()

    def test_the_absurd_value_never_reaches_the_arrays(self, assessed):
        _result, arrays, _net, _layer, _test = assessed
        assert np.nanmax(arrays["sigma_nn"]) < _OUT_OF_BOX_SIGMA


class TestMetricsDidNotMove:
    """Masking must change which points are evaluated, not how they reduce.

    Every metric already reduced over ``assessment_mask``, so the
    windowed values the assessor now computes directly are the same
    values it used to slice out of the full-trace result.  These
    assertions are exact because the stub model is elementwise numpy.

    On a *real* network they would not be: a float32 GEMM accumulates
    in a different order for a windowed batch than for the full trace.
    Measured on ``DYNML_SS316_0009`` / run 001 — 3.7e-4 MPa on
    predictions near 1000 MPa, 2.8e-8 MPa on RMSE (3.7e-10 relative).
    That is reassociation noise, not a semantic change, but it means a
    regression test against pre-2026-08-07 CSVs needs a tolerance.
    """

    def test_n_points_is_the_window_size(self, assessed):
        result, _arrays, _net, _layer, _test = assessed
        assert result["per_test"][0]["n_points"] == 20

    def test_rmse_matches_the_windowed_reference(self, assessed):
        result, _arrays, _net, _layer, test = assessed
        mask = test.assessment_mask
        expected = float(np.sqrt(np.mean(
            (_IN_WINDOW_SIGMA - test.stress[mask]) ** 2
        )))
        assert result["per_test"][0]["RMSE"] == pytest.approx(expected, rel=1e-6)

    def test_adequacy_uses_the_windowed_offset(self, assessed):
        """σ_NN − σ_model is the stub's 25 MPa offset, everywhere in window."""
        result, _arrays, _net, _layer, _test = assessed
        row = result["per_test"][0]
        assert row["RMSE_r"] == pytest.approx(25.0, rel=1e-6)
        assert row["adequacy_ratio"] == pytest.approx(
            25.0 / row["RMSE"], rel=1e-6,
        )

    def test_strain_rate_mean_excludes_the_tail(self, assessed):
        """The collapsed-rate tail must not drag the reported rate down."""
        result, _arrays, _net, _layer, _test = assessed
        assert result["per_test"][0]["strain_rate_mean"] == pytest.approx(2000.0)


class TestDegenerateWindow:

    def test_no_loading_window_falls_back_to_all_points(self, tmp_path):
        """``assessment_mask`` degrades to every point, so nothing is NaN.

        A dataset that never carried ``w_point`` behaves exactly as it
        did before the masking change.
        """
        test = _make_test()
        test.w_point = np.zeros(len(test.stress))
        # Rates stay above the stub floor so the fallback is observable
        # rather than swamped by the absurd out-of-box value.
        test.strain_rate = np.full(len(test.stress), 2000.0)
        arrays = ModelAssessor(
            _RecordingModel(), _RecordingModel(offset=25.0),
            _dataset(test), tmp_path, "cpu",
        ).assess()["per_test_arrays"]["T1"]
        assert arrays["in_window"].sum() == len(test.stress)
        for col in _MODEL_COLS:
            assert np.isfinite(arrays[col]).all(), col


class TestResidualCsv:

    def _rows(self, tmp_path):
        path = tmp_path / "assessment" / "residuals" / "T1_residual.csv"
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def test_one_row_per_sample(self, assessed, tmp_path):
        _result, _arrays, _net, _layer, test = assessed
        assert len(self._rows(tmp_path)) == len(test.stress)

    def test_out_of_window_rows_carry_nan(self, assessed, tmp_path):
        out = [r for r in self._rows(tmp_path) if r["in_window"] == "0"]
        assert out
        for row in out:
            for col in _MODEL_COLS:
                assert np.isnan(float(row[col])), col
            # Measured columns remain readable on the same row.
            assert np.isfinite(float(row["sigma_obs"]))

    def test_in_window_rows_carry_numbers(self, assessed, tmp_path):
        inside = [r for r in self._rows(tmp_path) if r["in_window"] == "1"]
        assert inside
        for row in inside:
            assert float(row["sigma_nn"]) == pytest.approx(_IN_WINDOW_SIGMA)


# ----------------------------------------------------------------------
# Surface-gate profile wiring
# ----------------------------------------------------------------------

class TestSurfaceGateProfile:
    """The gate is scored against the calibrated model's own profile.

    ``evaluate_surface_gate`` defaults to the JC profile, and until this
    was wired the assessor took that default for every model.  The
    thresholds were all fit on Johnson-Cook campaigns and two do not
    transfer, so Zerilli-Armstrong runs were scored against criteria
    calibrated on someone else's surfaces: 116 of 116 ZA runs rejected,
    including all nine the operator had accepted on surface review.

    The failure was invisible from the call site — a wrong profile is
    still a valid profile, so nothing raised and nothing logged, and the
    verdict written to the card looked exactly like a real one.  All 37
    ``ZAPINN_SS316_017``-``053`` runs exported 2026-08-14 carry JC
    verdicts because of it.
    """

    def _profile_used(self, monkeypatch, tmp_path, model):
        """Assess one run with a stub gate and return the profile it saw."""
        import dynamat.models.calibration.pinn.assessment.model_assessor as ma

        seen = {}

        def _fake_gate(network, dataset, device="cpu", profile=None,
                       parameter_layer=None):
            seen["profile"] = profile
            seen["parameter_layer"] = parameter_layer
            return {"gate_passed": 1.0}

        monkeypatch.setattr(ma, "evaluate_surface_gate", _fake_gate)

        layer = _RecordingModel(offset=25.0)
        layer.model = model
        result = ma.ModelAssessor(
            _RecordingModel(), layer, _dataset(_make_test()), tmp_path, "cpu",
        ).assess()
        # The stub's verdict must reach the summary under the surface_
        # prefix the DQV writer reads.
        assert result["summary"]["surface_gate_passed"] == 1.0
        # The forward-bias criterion reads the head: the assessor must
        # hand over its own parameter layer, not leave the gate blind.
        assert seen["parameter_layer"] is layer
        return seen["profile"]

    def test_zerilli_armstrong_run_is_scored_with_the_za_profile(
        self, monkeypatch, tmp_path,
    ):
        assert self._profile_used(
            monkeypatch, tmp_path, ZERILLI_ARMSTRONG_FCC,
        ) is ZA_SURFACE_PROFILE

    def test_johnson_cook_run_is_scored_with_the_jc_profile(
        self, monkeypatch, tmp_path,
    ):
        assert self._profile_used(
            monkeypatch, tmp_path, JOHNSON_COOK,
        ) is JC_SURFACE_PROFILE

    def test_a_profile_is_always_passed_explicitly(self, monkeypatch, tmp_path):
        """Never rely on the callee's default.

        ``evaluate_surface_gate``'s default is the JC profile; if the
        assessor stops passing one, ZA runs silently regress to exactly
        the verdicts this fix corrected.
        """
        assert self._profile_used(
            monkeypatch, tmp_path, ZERILLI_ARMSTRONG_FCC,
        ) is not None

    def test_gate_failure_does_not_block_assessment(self, monkeypatch, tmp_path):
        """A layer with no model descriptor still assesses.

        The surface_ keys are absent — the established "gate unknown"
        signal — rather than the run failing outright.
        """
        result = ModelAssessor(
            _RecordingModel(), _RecordingModel(offset=25.0),
            _dataset(_make_test()), tmp_path, "cpu",
        ).assess()
        assert result["per_test"], "assessment must still produce metrics"
        assert "surface_gate_passed" not in result["summary"]

    def test_profile_identity_is_stamped_on_the_summary(
        self, monkeypatch, tmp_path,
    ):
        """The summary names the thresholds that judged it.

        The card writer turns these two strings into the card's
        ``dyn:usedSurfaceProfile`` link; without them a stored verdict
        cannot be traced to a threshold set — which is how every card
        written before 2026-08-14 became incomparable overnight.
        """
        import dynamat.models.calibration.pinn.assessment.model_assessor as ma

        monkeypatch.setattr(
            ma, "evaluate_surface_gate",
            lambda network, dataset, device="cpu", profile=None,
                   parameter_layer=None: {"gate_passed": 1.0},
        )
        layer = _RecordingModel(offset=25.0)
        layer.model = ZERILLI_ARMSTRONG_FCC
        summary = ma.ModelAssessor(
            _RecordingModel(), layer, _dataset(_make_test()), tmp_path, "cpu",
        ).assess()["summary"]
        assert summary["surface_profile"] == ZA_SURFACE_PROFILE.name
        assert summary["surface_profile_version"] == ZA_SURFACE_PROFILE.version

    def test_gate_unknown_runs_carry_no_profile_claim(self, tmp_path):
        """No verdict, no thresholds.

        A profile stamp on a run whose gate never evaluated would claim
        a judgement that never happened; the stamps must live and die
        with the surface_ keys.
        """
        summary = ModelAssessor(
            _RecordingModel(), _RecordingModel(offset=25.0),
            _dataset(_make_test()), tmp_path, "cpu",
        ).assess()["summary"]
        assert "surface_profile" not in summary
        assert "surface_profile_version" not in summary


class TestValidationSet:
    """Held-out tests are scored like the training tests and kept apart (H34)."""

    @staticmethod
    def _assess(tmp_path, validation):
        dataset = _dataset(_make_test("T1"))
        dataset.validation_tests = validation
        return ModelAssessor(
            _RecordingModel(), _RecordingModel(offset=25.0), dataset, tmp_path, "cpu",
        ).assess()

    def test_validation_rows_and_summary(self, tmp_path):
        result = self._assess(tmp_path, [_make_test("V1"), _make_test("V2")])
        assert [row["test_id"] for row in result["per_test"]] == ["T1"]
        assert [row["test_id"] for row in result["validation_per_test"]] == ["V1", "V2"]
        assert result["validation_summary"]["n_tests"] == 2
        assert set(result["validation_per_test_arrays"]) == {"V1", "V2"}
        assert result["summary"]["n_tests"] == 1

    def test_scored_the_same_way(self, tmp_path):
        """A held-out copy of the training test scores what the training test scores."""
        result = self._assess(tmp_path, [_make_test("V1")])
        train, held = result["per_test"][0], result["validation_per_test"][0]
        assert {k: v for k, v in held.items() if k not in ("test_id", "specimen_id")} == {
            k: v for k, v in train.items() if k not in ("test_id", "specimen_id")
        }

    def test_their_csvs_sit_beside_the_fits(self, tmp_path):
        self._assess(tmp_path, [_make_test("V1")])
        out = tmp_path / "assessment"
        assert (out / "validation_per_test_metrics.csv").exists()
        assert (out / "validation_summary.csv").exists()
        assert (out / "per_test_metrics.csv").exists()

    def test_none_held_out(self, tmp_path):
        result = self._assess(tmp_path, [])
        assert result["validation_per_test"] == []
        assert result["validation_summary"] is None
        assert not (tmp_path / "assessment" / "validation_summary.csv").exists()
