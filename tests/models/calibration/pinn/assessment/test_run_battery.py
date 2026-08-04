"""Tests for dynamat.models.calibration.pinn.assessment.run_battery.

The per-run diagnostic battery decomposes a trained
``SeparableNetwork`` into its four components and reports the numbers
the SS316 campaign established as a run's minimum description
(``docs/SS316_PINN_CAMPAIGN.md`` §3).

Networks here are hand-built: ``set_normalization`` is called on a real
:class:`SeparableNetwork` and then the branch / coupling sub-modules are
replaced with exact affine stubs.  That keeps the normalization path
(the rate axis is log-transformed before scaling) and the output
activation real while making every expected value closed-form —
a randomly initialised network would only support shape assertions.

Validates that:
- ``evaluate_components`` broadcasts its three inputs, returns all six
  documented fields, and satisfies ``sigma == out_act(backbone +
  delta)``; ``delta`` is all-zero on the pure-separable path.
- ``branch_profiles`` reports ``max/min`` over the **caller's** grid,
  so a wider (box-like) rate grid reports a larger ratio than the data
  range for the same network — the campaign's §3 warning, pinned.
- ``delta_swings`` degrades to an all-zero table with
  ``coupling_enabled=False`` when the network is pure separable, and
  reports the exact swing when coupling is present.
- ``band_monotonicity`` counts inverted levels per band and reports the
  drop below the running maximum as the depth, in MPa.
- ``rate_spread`` names the first rate at which stress drops.
- ``counterfactual_attribution`` attributes an inversion to whichever
  frozen component restores monotonicity — ``delta`` when the coupling
  carries it, ``T*`` when the temperature branch does.
- ``hardening_attribution`` accumulates ln-gains from the first point
  and flags T*-leakage when the temperature branch out-gains the strain
  branch below 5% strain.
- ``model_comparison`` / ``corner_probes`` pair the network against an
  analytic head and report absolute differences in MPa.
- ``saturation_profile`` counts saturated activation samples and
  constant (dead) units per hidden layer, skips the softplus output
  heads, and probes the coupling network only when one exists.  These
  tests use *real* ``SeparableNetwork`` sub-modules with hand-set
  weights — the probe walks ``nn.Sequential`` stacks, which the affine
  stubs are not.
- ``resolve_run_file`` prefers the ``<run_name>_`` prefixed form.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from dynamat.models.calibration.pinn.assessment import run_battery as rb  # noqa: E402
from dynamat.models.calibration.pinn.core.network import (  # noqa: E402
    SeparableNetwork,
)

EPS_RANGE = (0.0, 0.5)
RATE_RANGE = (100.0, 4000.0)
TSTAR_RANGE = (0.0, 1.0)


class _Affine(nn.Module):
    """``x -> intercept + slope * x`` on the normalized scalar input."""

    def __init__(self, intercept: float, slope: float):
        super().__init__()
        self.intercept = float(intercept)
        self.slope = float(slope)

    def forward(self, x):
        return self.intercept + self.slope * x


class _RateCoupling(nn.Module):
    """``(eps, rate, T*) -> intercept + slope * rate_norm`` coupling stub."""

    def __init__(self, intercept: float, slope: float):
        super().__init__()
        self.intercept = float(intercept)
        self.slope = float(slope)

    def forward(self, x):
        return (self.intercept + self.slope * x[..., 1:2])


def _network(
    *,
    f_eps=(1.0, 0.0),
    f_rate=(1.0, 0.0),
    f_temp=(1.0, 0.0),
    coupling=None,
) -> SeparableNetwork:
    """Build a network whose components are exact affine functions.

    ``set_normalization`` runs before the sub-module swap because it
    reads a device off ``next(self.parameters())`` — after the swap the
    stubs carry no parameters at all (which is itself the
    ``_device`` StopIteration path the battery has to tolerate).
    """
    net = SeparableNetwork(
        branch_dims=(2,), coupling_dims=None, activation="tanh",
    )
    net.set_normalization(EPS_RANGE, RATE_RANGE, TSTAR_RANGE)
    net.branch_eps = _Affine(*f_eps)
    net.branch_edot = _Affine(*f_rate)
    net.branch_Tstar = _Affine(*f_temp)
    net.coupling = coupling
    net.eval()
    return net


def _norm_rate(rate: float) -> float:
    """Normalized rate coordinate, mirroring ``_compute_norm_buffers``."""
    lo = math.log(RATE_RANGE[0])
    hi = math.log(RATE_RANGE[1])
    return (math.log(rate) - lo) / (hi - lo)


def _softplus(value: float) -> float:
    return float(np.log1p(np.exp(value)))


# ============================================================================
# evaluate_components
# ============================================================================

class TestEvaluateComponents:

    def test_returns_all_fields_with_broadcast_shape(self):
        net = _network()
        out = rb.evaluate_components(net, np.linspace(0.0, 0.4, 7), 1000.0, 0.01)
        for key in ("f_eps", "f_rate", "f_temp", "delta", "backbone", "sigma"):
            assert out[key].shape == (7,)

    def test_pure_separable_delta_is_zero(self):
        net = _network()
        out = rb.evaluate_components(net, [0.1, 0.2], [500.0, 3000.0], [0.0, 0.02])
        assert np.allclose(out["delta"], 0.0)

    def test_sigma_is_out_act_of_backbone_plus_delta(self):
        net = _network(
            f_eps=(2.0, 3.0), f_rate=(1.0, 0.5), f_temp=(1.0, -0.1),
            coupling=_RateCoupling(5.0, -2.0),
        )
        out = rb.evaluate_components(net, [0.1, 0.3], [500.0, 3000.0], [0.01, 0.05])
        expected = [
            _softplus(b + d)
            for b, d in zip(out["backbone"], out["delta"])
        ]
        assert np.allclose(out["sigma"], expected, rtol=1e-6)

    def test_branch_values_match_the_affine_stubs(self):
        # f_eps = 2 + 3 * (eps / 0.5) evaluated at eps = 0.25 -> 3.5
        net = _network(f_eps=(2.0, 3.0))
        out = rb.evaluate_components(net, 0.25, 1000.0, 0.0)
        assert out["f_eps"] == pytest.approx(3.5, rel=1e-5)

    def test_missing_normalization_raises(self):
        net = SeparableNetwork(branch_dims=(2,), coupling_dims=None)
        with pytest.raises(RuntimeError, match="set_normalization"):
            rb.evaluate_components(net, 0.1, 1000.0, 0.0)


# ============================================================================
# branch_profiles
# ============================================================================

class TestBranchProfiles:

    def test_ratio_is_max_over_min_on_the_given_grid(self):
        net = _network(f_eps=(1.0, 2.0))
        prof = rb.branch_profiles(
            net, np.linspace(0.0, 0.5, 11), [500.0, 3000.0], [0.0, 0.05],
        )
        # f_eps sweeps 1.0 -> 3.0 across the normalized [0, 1] strain axis.
        assert prof["eps"]["minimum"] == pytest.approx(1.0, rel=1e-5)
        assert prof["eps"]["maximum"] == pytest.approx(3.0, rel=1e-5)
        assert prof["eps"]["ratio"] == pytest.approx(3.0, rel=1e-5)
        assert prof["eps"]["monotone"] is True

    def test_box_grid_reports_a_larger_ratio_than_the_data_range(self):
        # The campaign's §3 warning as an assertion: the same network
        # reads much hotter when swept over the normalization box
        # (rate axis down to 1 /s) than over the rates tests actually
        # ran at.  Which grid the caller passes is the whole result.
        net = _network(f_rate=(1.0, 4.0))
        data_grid = np.geomspace(220.0, 4000.0, 20)
        box_grid = np.geomspace(1.0, 4000.0, 20)
        data = rb.branch_profiles(net, [0.0, 0.5], data_grid, [0.0, 0.05])
        box = rb.branch_profiles(net, [0.0, 0.5], box_grid, [0.0, 0.05])
        assert box["rate"]["ratio"] > data["rate"]["ratio"]

    def test_non_monotone_branch_is_flagged(self):
        net = _network(f_temp=(3.0, -1.0))
        prof = rb.branch_profiles(net, [0.0, 0.5], [500.0, 3000.0], [0.0, 0.5])
        assert prof["temp"]["monotone"] is False

    def test_empty_grid_raises(self):
        net = _network()
        with pytest.raises(ValueError, match="eps_grid is empty"):
            rb.branch_profiles(net, [], [500.0], [0.0])


# ============================================================================
# delta_swings
# ============================================================================

class TestDeltaSwings:

    def test_pure_separable_reports_zero_swing(self):
        net = _network()
        out = rb.delta_swings(
            net, [0.005, 0.01], [500.0, 2000.0], lambda e, r: 0.01,
        )
        assert out["coupling_enabled"] is False
        assert out["max_swing_mpa"] == 0.0
        assert all(row["swing_mpa"] == 0.0 for row in out["rows"])
        assert all(set(row["deltas"]) == {0.0} for row in out["rows"])

    def test_swing_matches_the_coupling_stub(self):
        net = _network(coupling=_RateCoupling(0.0, -100.0))
        out = rb.delta_swings(
            net, [0.01], [500.0, 3000.0], lambda e, r: 0.0,
        )
        expected = 100.0 * abs(_norm_rate(3000.0) - _norm_rate(500.0))
        assert out["coupling_enabled"] is True
        assert out["max_swing_mpa"] == pytest.approx(expected, rel=1e-4)

    def test_rates_and_row_shape_are_reported(self):
        net = _network(coupling=_RateCoupling(1.0, 1.0))
        out = rb.delta_swings(
            net, [0.005, 0.02, 0.04], [500.0, 1500.0, 3000.0],
            lambda e, r: 0.01,
        )
        assert out["rates"] == (500.0, 1500.0, 3000.0)
        assert [row["strain"] for row in out["rows"]] == [0.005, 0.02, 0.04]
        assert all(len(row["deltas"]) == 3 for row in out["rows"])


# ============================================================================
# band_monotonicity / rate_spread
# ============================================================================

def _monotone_curves():
    eps = np.linspace(0.0, 0.3, 31)
    return {
        rate: (eps, 500.0 + 100.0 * eps + 0.01 * rate)
        for rate in (500.0, 1000.0, 2000.0, 3000.0)
    }


class TestBandMonotonicity:

    def test_monotone_family_has_no_inversions(self):
        bands = rb.band_monotonicity(_monotone_curves())
        assert sum(b["inverted"] for b in bands) == 0
        assert all(b["max_depth_mpa"] == 0.0 for b in bands)

    def test_levels_are_partitioned_across_bands(self):
        bands = rb.band_monotonicity(_monotone_curves())
        assert sum(b["levels"] for b in bands) == 31

    def test_injected_dip_is_counted_with_its_depth(self):
        curves = {k: (v[0], v[1].copy()) for k, v in _monotone_curves().items()}
        eps = curves[500.0][0]
        idx = int(np.argmin(np.abs(eps - 0.02)))   # inside band [0, 0.05)
        curves[3000.0][1][idx] -= 40.0             # top rate drops below 2000/s
        bands = rb.band_monotonicity(curves)
        low = bands[0]
        assert low["band"] == (0.0, 0.05)
        assert low["inverted"] == 1
        assert low["max_depth_mpa"] == pytest.approx(30.0, abs=1e-6)
        assert low["max_depth_strain"] == pytest.approx(float(eps[idx]))
        assert sum(b["inverted"] for b in bands[1:]) == 0

    def test_curves_need_not_share_a_strain_grid(self):
        curves = {
            500.0: (np.linspace(0.0, 0.3, 31), np.full(31, 600.0)),
            2000.0: (np.linspace(0.0, 0.3, 17), np.full(17, 700.0)),
        }
        bands = rb.band_monotonicity(curves)
        assert sum(b["inverted"] for b in bands) == 0

    def test_empty_mapping_raises(self):
        with pytest.raises(ValueError, match="curves is empty"):
            rb.band_monotonicity({})


class TestRateSpread:

    def test_ordered_sweep_reports_percent_change(self):
        out = rb.rate_spread(_monotone_curves(), 0.15)
        assert out["ordered"] is True
        assert out["first_inversion_rate"] is None
        expected = ((out["sigma_hi"] / out["sigma_lo"]) - 1.0) * 100.0
        assert out["pct_change"] == pytest.approx(expected)

    def test_inversion_names_the_first_offending_rate(self):
        curves = {k: (v[0], v[1].copy()) for k, v in _monotone_curves().items()}
        curves[2000.0] = (curves[2000.0][0], curves[2000.0][1] - 100.0)
        out = rb.rate_spread(curves, 0.15)
        assert out["ordered"] is False
        assert out["first_inversion_rate"] == 2000.0


# ============================================================================
# counterfactual_attribution
# ============================================================================

def _rate_curves(rates, tstar_of_rate):
    eps = np.linspace(0.0, 0.3, 31)
    return {r: (eps, np.full(eps.size, tstar_of_rate(r))) for r in rates}


class TestCounterfactualAttribution:

    def test_monotone_family_attributes_nothing(self):
        net = _network(f_rate=(1.0, 1.0))
        curves = _rate_curves([500.0, 1000.0, 2000.0, 3000.0], lambda r: 0.01)
        bands = rb.counterfactual_attribution(net, curves)
        assert all(b["inverted"] == 0 for b in bands)
        assert all(b["carrier"] is None for b in bands)

    def test_coupling_carried_inversion_attributes_to_delta(self):
        # backbone is flat; delta falls with rate, so sigma falls with
        # rate.  Freezing delta at the reference rate flattens sigma —
        # the only freeze that restores monotonicity.
        net = _network(coupling=_RateCoupling(500.0, -300.0))
        curves = _rate_curves([500.0, 1000.0, 2000.0, 3000.0], lambda r: 0.01)
        bands = rb.counterfactual_attribution(net, curves)
        low = bands[0]
        assert low["inverted"] == low["levels"] > 0
        assert low["restored_by_delta"] == low["inverted"]
        assert low["restored_by_rate"] == 0
        assert low["carrier"] == "delta"

    def test_temperature_carried_inversion_attributes_to_tstar(self):
        # f_temp falls with T*, T* rises with rate, f_rate rises only
        # slightly — the product falls with rate.  Freezing T* at the
        # reference curve restores the (mild) rate ordering.
        net = _network(f_rate=(1.0, 0.01), f_temp=(10.0, -50.0))
        curves = _rate_curves(
            [500.0, 1000.0, 2000.0, 3000.0], lambda r: r / 3000.0 * 0.02,
        )
        bands = rb.counterfactual_attribution(net, curves)
        low = bands[0]
        assert low["inverted"] > 0
        assert low["restored_by_tstar"] == low["inverted"]
        assert low["carrier"] == "T*"

    def test_reference_rate_snaps_to_an_available_curve(self):
        net = _network(coupling=_RateCoupling(500.0, -300.0))
        curves = _rate_curves([500.0, 1000.0], lambda r: 0.01)
        bands = rb.counterfactual_attribution(net, curves, reference_rate=9999.0)
        assert bands[0]["carrier"] == "delta"


# ============================================================================
# hardening_attribution
# ============================================================================

class TestHardeningAttribution:

    def test_ln_gains_accumulate_from_the_first_point(self):
        net = _network(f_eps=(1.0, 2.0))
        strains = np.array([0.0, 0.25, 0.5])
        out = rb.hardening_attribution(net, strains, np.zeros(3), 2000.0)
        gains = [row["ln_gain_eps"] for row in out["rows"]]
        assert gains[0] == pytest.approx(0.0, abs=1e-9)
        assert gains[1] == pytest.approx(math.log(2.0), rel=1e-5)
        assert gains[2] == pytest.approx(math.log(3.0), rel=1e-5)

    def test_strain_dominant_hardening_reports_no_leakage(self):
        net = _network(f_eps=(1.0, 5.0), f_temp=(1.0, 0.01))
        strains = np.array([0.004, 0.01, 0.03, 0.06])
        tstars = strains * 0.2
        out = rb.hardening_attribution(net, strains, tstars, 2000.0)
        assert out["leakage"] is False
        assert out["leakage_strain"] is None

    def test_temperature_out_gaining_strain_flags_leakage(self):
        net = _network(f_eps=(1.0, 0.01), f_temp=(1.0, 5.0))
        strains = np.array([0.004, 0.01, 0.03, 0.06])
        tstars = strains * 0.2
        out = rb.hardening_attribution(net, strains, tstars, 2000.0)
        assert out["leakage"] is True
        assert out["leakage_strain"] == pytest.approx(0.01)

    def test_length_mismatch_raises(self):
        net = _network()
        with pytest.raises(ValueError, match="same length"):
            rb.hardening_attribution(net, [0.1, 0.2], [0.01], 2000.0)

    def test_empty_trajectory_is_empty_not_an_error(self):
        net = _network()
        out = rb.hardening_attribution(net, [], [], 2000.0)
        assert out["rows"] == []
        assert out["leakage"] is False


# ============================================================================
# model_comparison / corner_probes
# ============================================================================

def _constant_analytic(value: float):
    def _call(eps, edot, tstar):
        return torch.full_like(eps, value)
    return _call


class TestModelComparison:

    def test_absolute_difference_against_a_constant_head(self):
        net = _network(f_eps=(700.0, 0.0))
        rows = rb.model_comparison(
            net, _constant_analytic(600.0), [0.004, 0.01], 2000.0, [0.0, 0.001],
        )
        assert len(rows) == 2
        for row in rows:
            assert row["sigma_model"] == pytest.approx(600.0)
            assert row["abs_diff_mpa"] == pytest.approx(
                abs(row["sigma_nn"] - 600.0),
            )

    def test_length_mismatch_raises(self):
        net = _network()
        with pytest.raises(ValueError, match="same length"):
            rb.model_comparison(
                net, _constant_analytic(1.0), [0.1, 0.2], 2000.0, [0.0],
            )


class TestCornerProbes:

    def test_three_corners_in_documented_order(self):
        net = _network(f_eps=(500.0, 100.0))
        rows = rb.corner_probes(
            net, _constant_analytic(600.0), (0.01, 0.30), (0.0, 0.08), 2000.0,
        )
        assert [r["strain"] for r in rows] == pytest.approx(
            [0.30, 0.01, 0.155],
        )
        assert [r["tstar"] for r in rows] == pytest.approx([0.0, 0.08, 0.04])
        assert all(r["rate"] == 2000.0 for r in rows)


# ============================================================================
# saturation_profile
# ============================================================================

def _real_network(**kwargs) -> SeparableNetwork:
    """Real (non-stubbed) network with normalization set — the probe
    iterates ``nn.Sequential`` stacks, so the affine stubs don't apply."""
    net = SeparableNetwork(activation="tanh", **kwargs)
    net.set_normalization(EPS_RANGE, RATE_RANGE, TSTAR_RANGE)
    net.eval()
    return net


class TestSaturationProfile:

    def test_counts_saturated_samples_and_constant_units(self):
        # Four hand-set units on the strain branch, swept over the
        # normalized grid x in {0.0, 0.1, ..., 1.0} (11 points):
        #   unit 0: tanh(1000x - 500) — saturated at 10/11 points
        #     (x = 0.5 gives tanh(0) = 0), range 2 -> step feature,
        #     NOT constant.
        #   unit 1: tanh(0)            — constant 0, never saturated.
        #   unit 2: tanh(0.1x)         — healthy: small, range ~0.0997
        #     which sits above the 0.05 constant threshold.
        #   unit 3: tanh(1000x)        — saturated at 10/11 points
        #     (x = 0 gives 0), range 1 -> not constant.
        net = _real_network(branch_dims=(4,), coupling_dims=None)
        with torch.no_grad():
            lin = net.branch_eps[0]
            lin.weight[:] = torch.tensor([[1000.0], [0.0], [0.1], [1000.0]])
            lin.bias[:] = torch.tensor([-500.0, 0.0, 0.0, 0.0])
        prof = rb.saturation_profile(
            net, np.linspace(0.0, 0.5, 11), [500.0, 3000.0], [0.0, 0.05],
        )
        eps = prof["eps"]
        assert eps["units"] == 4
        assert len(eps["layers"]) == 1
        assert eps["layers"][0]["units"] == 4
        assert eps["constant_units"] == 1
        assert eps["frac_saturated"] == pytest.approx(20.0 / 44.0)

    def test_softplus_output_head_is_not_probed(self):
        # branch_dims (4, 3) -> exactly two hidden tanh layers with
        # 4 + 3 units; the final Linear->Softplus head must not add a
        # third layer to the report.
        net = _real_network(branch_dims=(4, 3), coupling_dims=None)
        prof = rb.saturation_profile(
            net, np.linspace(0.0, 0.5, 5), [500.0, 3000.0], [0.0, 0.05],
        )
        for key in ("eps", "rate", "temp"):
            assert [lyr["units"] for lyr in prof[key]["layers"]] == [4, 3]
            assert prof[key]["units"] == 7

    def test_pure_separable_reports_no_coupling(self):
        net = _real_network(branch_dims=(2,), coupling_dims=None)
        prof = rb.saturation_profile(
            net, [0.0, 0.5], [500.0, 3000.0], [0.0, 0.05],
        )
        assert prof["coupling"] is None

    def test_coupling_network_is_probed_over_the_mesh(self):
        net = _real_network(branch_dims=(2,), coupling_dims=(3, 2))
        prof = rb.saturation_profile(
            net, np.linspace(0.0, 0.5, 5), np.geomspace(500.0, 3000.0, 5),
            np.linspace(0.0, 0.05, 5),
        )
        coupling = prof["coupling"]
        assert coupling is not None
        assert [lyr["units"] for lyr in coupling["layers"]] == [3, 2]
        assert coupling["units"] == 5

    def test_thresholds_are_echoed_back(self):
        net = _real_network(branch_dims=(2,), coupling_dims=None)
        prof = rb.saturation_profile(
            net, [0.0, 0.5], [500.0, 3000.0], [0.0, 0.05],
            saturation_tol=0.9, constant_range=0.1,
        )
        assert prof["saturation_tol"] == 0.9
        assert prof["constant_range"] == 0.1

    def test_empty_grid_raises(self):
        net = _real_network(branch_dims=(2,), coupling_dims=None)
        with pytest.raises(ValueError, match="rate_grid is empty"):
            rb.saturation_profile(net, [0.1], [], [0.0])

    def test_missing_normalization_raises(self):
        net = SeparableNetwork(branch_dims=(2,), coupling_dims=None)
        with pytest.raises(RuntimeError, match="set_normalization"):
            rb.saturation_profile(net, [0.1], [500.0], [0.0])


# ============================================================================
# resolve_run_file
# ============================================================================

class TestResolveRunFile:

    def test_prefers_the_prefixed_form(self, tmp_path):
        run = tmp_path / "PINN_SS316_001"
        run.mkdir()
        (run / "checkpoint_final.pt").write_bytes(b"bare")
        (run / "PINN_SS316_001_checkpoint_final.pt").write_bytes(b"prefixed")
        found = rb.resolve_run_file(run, "checkpoint_final.pt")
        assert found.name == "PINN_SS316_001_checkpoint_final.pt"

    def test_falls_back_to_the_bare_form(self, tmp_path):
        run = tmp_path / "tmp_run"
        run.mkdir()
        (run / "checkpoint_final.pt").write_bytes(b"bare")
        assert rb.resolve_run_file(run, "checkpoint_final.pt").name == (
            "checkpoint_final.pt"
        )

    def test_missing_file_returns_none(self, tmp_path):
        assert rb.resolve_run_file(tmp_path, "checkpoint_final.pt") is None


class TestCheckpointEpochs:

    def test_reads_epoch_and_tolerates_absent_stages(self, tmp_path):
        run = tmp_path / "PINN_SS316_002"
        run.mkdir()
        torch.save({"epoch": 7092}, run / "checkpoint_best_data.pt")
        epochs = rb.checkpoint_epochs(run)
        assert epochs["best_data"] == 7092
        assert epochs["final"] is None

    def test_unreadable_checkpoint_degrades_to_none(self, tmp_path):
        run = tmp_path / "PINN_SS316_003"
        run.mkdir()
        (run / "checkpoint_final.pt").write_bytes(b"not a torch archive")
        assert rb.checkpoint_epochs(run)["final"] is None
