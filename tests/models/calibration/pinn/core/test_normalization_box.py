"""Tests for the network input box (:meth:`PINNTrainer._set_normalization`).

The box scales each 1D branch's ``[0, 1]`` input axis.  It must cover the
span some loss term actually supervises and no more — a branch scaled
over a wider span resolves the supervised region at a fraction of its
capacity and runs free over the rest.

The load-bearing case is the rate axis.  Every SHPB test ramps through
near-zero strain rate on its way into the loading window, so a box taken
over the raw traces has its minimum at that ramp, which
:func:`~dynamat.models.calibration.pinn.core.network._compute_norm_buffers`
clamps to 1 /s.  On the SS316 campaign that put all 22-24 tests in the top
19-25% of the ``f_rate`` axis; run 002 (22 tests, 0028 + 0036 excluded)
then went non-monotonic in rate across 383-795 /s — inside the gap between
the plotted floor and the data-support floor — while its anchor divisor
collapsed 220x against run 001.

Validates that:
- the rate axis takes the sustained-rate envelope, not the ramp minimum;
- the strain and T* axes drop out-of-window points;
- the normalization box and the off-trajectory collocation box agree,
  since both now read :func:`_sustained_rate_box`;
- a slower test still lowers the edge (the envelope is data-driven, not a
  hard floor), down to the 1 /s clamp the forward path shares.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dynamat.models.calibration.pinn.core.config import TrainingConfig  # noqa: E402
from dynamat.models.calibration.pinn.core.training import (  # noqa: E402
    PINNTrainer,
    _sustained_rate_box,
)
from dynamat.models.constitutive import ParameterBounds  # noqa: E402
from dynamat.ontology.query.calibration_experiment_loader import (  # noqa: E402
    CalibrationDataset,
    TestData as CalibTestData,  # rename: pytest collects classes named ``Test*``
)

N_POINTS = 400
RAMP = 40  # leading points masked out of the loading window


def _make_test(
    sustained_rate: float,
    seed: int = 0,
    peak_strain: float = 0.30,
    tstar_peak: float = 0.05,
) -> CalibTestData:
    """Test whose rate ramps 0 -> ``sustained_rate`` then holds.

    The first ``RAMP`` points are masked out of ``w_point``, mimicking the
    loader's amplitude gates: they carry the ramp-through-zero rates, the
    elastic strain toe, and ``T* = 0``.
    """
    time = np.linspace(0.0, 1e-4, N_POINTS)
    strain = np.linspace(0.0, peak_strain, N_POINTS)
    rate = np.full(N_POINTS, sustained_rate)
    rate[:RAMP] = np.linspace(0.0, sustained_rate, RAMP)
    w_point = np.ones(N_POINTS)
    w_point[:RAMP] = 0.0
    return CalibTestData(
        test_uri=f"http://example.org/test/{seed}",
        specimen_uri=f"http://example.org/spec/{seed}",
        test_id=f"T{seed}",
        specimen_id=f"S{seed}",
        time=time,
        stress=300.0 + 400.0 * strain ** 0.3,
        strain=strain,
        strain_rate=rate,
        T_star=np.linspace(0.0, tstar_peak, N_POINTS),
        w_point=w_point,
        loading_start=0,
        loading_end=N_POINTS - 1,
        assessment_start=0,
        assessment_end=N_POINTS - 1,
        w_test=1.0,
    )


def _dataset(*tests: CalibTestData) -> CalibrationDataset:
    bounds = ParameterBounds(bounds={
        "A": (100.0, 500.0), "B": (50.0, 800.0), "n": (0.05, 1.0),
        "C": (0.001, 0.1), "m": (0.5, 2.0),
    })
    return CalibrationDataset(
        material_uri="dyn:TestMaterial",
        material_name="TestMaterial",
        tests=list(tests),
        manifest=[],
        density=2700.0,
        specific_heat=896.0,
        melting_point=933.0,
        T_room=293.0,
        jc_bounds=bounds,
        edot_ref=2000.0,
    )


def _trainer(dataset: CalibrationDataset, tmp_path) -> PINNTrainer:
    return PINNTrainer(
        dataset, TrainingConfig(), output_dir=tmp_path, device="cpu", seed=0,
    )


class TestRateAxisUsesTheSustainedEnvelope:
    """The rate edge is the slowest *sustained* condition, not the ramp."""

    def test_lower_edge_is_the_slowest_window_median(self, tmp_path):
        ds = _dataset(_make_test(1000.0, seed=0), _make_test(3000.0, seed=1))
        lo, _ = _trainer(ds, tmp_path).network.get_normalization()[1]
        assert lo == pytest.approx(1000.0, rel=1e-4)

    def test_ramp_through_zero_does_not_reach_the_box(self, tmp_path):
        # Raw traces start at 0 /s; the old box took that, clamped it to
        # 1.0, and compressed every test into the top of the axis.
        ds = _dataset(_make_test(1000.0, seed=0), _make_test(3000.0, seed=1))
        lo, _ = _trainer(ds, tmp_path).network.get_normalization()[1]
        assert lo > 1.0

    def test_data_spans_the_whole_normalized_axis(self, tmp_path):
        ds = _dataset(_make_test(1000.0, seed=0), _make_test(3000.0, seed=1))
        net = _trainer(ds, tmp_path).network
        lo, hi = net.get_normalization()[1]
        ln_lo, ln_hi = math.log(lo), math.log(hi)
        # Slowest and fastest sustained conditions land on the axis ends.
        x_slow = (math.log(1000.0) - ln_lo) / (ln_hi - ln_lo)
        x_fast = (math.log(3000.0) - ln_lo) / (ln_hi - ln_lo)
        assert x_slow == pytest.approx(0.0, abs=1e-3)
        assert x_fast == pytest.approx(1.0, abs=1e-3)

    def test_a_slow_test_lowers_the_edge(self, tmp_path):
        # The envelope is data-driven, not a hard floor: adding a slower
        # test moves the axis end down with it.
        ds = _dataset(_make_test(50.0, seed=0), _make_test(3000.0, seed=1))
        lo, _ = _trainer(ds, tmp_path).network.get_normalization()[1]
        assert lo == pytest.approx(50.0, rel=1e-3)

    def test_sub_one_per_second_edge_reads_back_clamped(self, tmp_path):
        """Contract: the f_rate axis cannot go below 1 /s.

        ``_sustained_rate_box`` reports the true envelope, but
        :func:`~..network._compute_norm_buffers` floors the stored axis at
        1 /s and :func:`~..network._normalize_inputs` clamps incoming rates
        the same way, so the branch is undefined below that either way.
        Consistent end to end, and out of reach of the SHPB campaigns this
        trainer serves (slowest sustained rate on SS316 is 560 /s).

        Latent, deferred: a genuinely quasi-static campaign (sustained rate
        < 1 /s) would silently collapse its whole rate axis onto the clamp.
        Trigger — feeding this trainer a quasi-static or servo-hydraulic
        dataset. Not a one-liner: lifting it means changing
        ``_normalize_inputs`` in the forward path, which shifts the input
        scaling of every existing checkpoint.
        """
        assert _sustained_rate_box([_make_test(0.01, seed=0)])[0] == (
            pytest.approx(0.01, rel=1e-6)
        )
        ds = _dataset(_make_test(0.01, seed=0), _make_test(3000.0, seed=1))
        lo, _ = _trainer(ds, tmp_path).network.get_normalization()[1]
        assert lo == pytest.approx(1.0, rel=1e-6)


class TestOutOfWindowPointsAreExcluded:
    """Strain and T* axes see in-window points only."""

    def test_strain_floor_is_the_in_window_minimum(self, tmp_path):
        ds = _dataset(_make_test(2000.0, peak_strain=0.30))
        lo, hi = _trainer(ds, tmp_path).network.get_normalization()[0]
        expected_lo = np.linspace(0.0, 0.30, N_POINTS)[RAMP]
        assert lo == pytest.approx(expected_lo, rel=1e-4)
        assert hi == pytest.approx(0.30, rel=1e-4)
        assert lo > 0.0, "the masked elastic toe must not set the floor"

    def test_tstar_floor_is_the_in_window_minimum(self, tmp_path):
        ds = _dataset(_make_test(2000.0, tstar_peak=0.05))
        lo, hi = _trainer(ds, tmp_path).network.get_normalization()[2]
        expected_lo = np.linspace(0.0, 0.05, N_POINTS)[RAMP]
        assert lo == pytest.approx(expected_lo, rel=1e-4)
        assert hi == pytest.approx(0.05, rel=1e-4)


class TestBothRateBoxesAgree:
    """Normalization and off-trajectory collocation read one helper."""

    def test_boxes_match(self, tmp_path):
        ds = _dataset(_make_test(1000.0, seed=0), _make_test(3000.0, seed=1))
        trainer = _trainer(ds, tmp_path)
        norm_lo, norm_hi = trainer.network.get_normalization()[1]
        off_lo, off_hi = (math.exp(v) for v in trainer._off_log_edot_range)
        assert norm_lo == pytest.approx(off_lo, rel=1e-5)
        assert norm_hi == pytest.approx(off_hi, rel=1e-5)

    def test_helper_floors_a_degenerate_campaign(self, tmp_path):
        # Every rate at/below the numerical floor: lo clamps and hi must
        # still be strictly above it, or the ln-space range is inverted.
        lo, hi = _sustained_rate_box([_make_test(1e-9, seed=0)])
        assert lo > 0.0
        assert hi > lo


class TestInputDomainOverrides:
    """``TrainingConfig.{eps,rate,tstar}_box_{min,max}``.

    All six are overrides on top of the derived envelope.  ``None`` means
    "derive from the dataset", which is what every run before 2026-08-06
    did, so an untouched config must train exactly as it used to.

    An override may sit *outside* the campaign envelope on purpose:
    widening an edge extends off-trajectory physics supervision past the
    data, which is the fix for a surface exported or plotted outside its
    own support (SS316 run 002 exports a MAT_224 curve at 500 /s from a
    22-test campaign whose slowest sustained rate is 964.7 /s).

    The reference strain rate is deliberately NOT among them — it belongs
    to the bounds card, since a C corridor is authored for a reference
    rate and the two are inseparable.
    """

    def _ds(self):
        return _dataset(_make_test(1000.0, seed=0), _make_test(3000.0, seed=1))

    def _cfg(self, **over):
        return TrainingConfig(
            max_epochs=4, phase1_epochs=1, phase2_start=1, phase3_start=2,
            anchor_branches=True, **over,
        )

    def _trained(self, tmp_path, **over):
        return PINNTrainer(
            self._ds(), self._cfg(**over), output_dir=tmp_path,
            device="cpu", seed=0,
        )

    def test_rate_floor_widens_below_the_slowest_test(self, tmp_path):
        tr = self._trained(tmp_path, rate_box_min=200.0)
        assert tr.network.get_normalization()[1][0] == pytest.approx(200.0, rel=1e-4)

    def test_rate_ceiling_widens_above_the_fastest_test(self, tmp_path):
        tr = self._trained(tmp_path, rate_box_max=6000.0)
        assert tr.network.get_normalization()[1][1] == pytest.approx(6000.0, rel=1e-4)

    def test_strain_edges_override(self, tmp_path):
        tr = self._trained(tmp_path, eps_box_min=0.0, eps_box_max=0.6)
        lo, hi = tr.network.get_normalization()[0]
        assert (lo, hi) == (pytest.approx(0.0, abs=1e-6),
                            pytest.approx(0.6, rel=1e-4))

    def test_tstar_edges_override(self, tmp_path):
        # The edge that matters for a hot FEA run: f_temp is otherwise
        # scaled over the adiabatic sliver the campaign happened to reach.
        tr = self._trained(tmp_path, tstar_box_min=0.0, tstar_box_max=0.30)
        lo, hi = tr.network.get_normalization()[2]
        assert (lo, hi) == (pytest.approx(0.0, abs=1e-6),
                            pytest.approx(0.30, rel=1e-4))

    def test_override_moves_both_boxes_together(self, tmp_path):
        # The whole point of the shared _input_box: a branch scaled over a
        # span the collocation sampler does not cover is the run-002 defect.
        tr = self._trained(tmp_path, eps_box_max=0.6, rate_box_min=200.0,
                           rate_box_max=6000.0, tstar_box_max=0.30)
        eps_n, rate_n, tst_n = tr.network.get_normalization()
        off_rate = tuple(math.exp(v) for v in tr._off_log_edot_range)
        assert tr._off_eps_range[1] == pytest.approx(eps_n[1], rel=1e-5)
        assert tr._off_Tstar_range[1] == pytest.approx(tst_n[1], rel=1e-5)
        assert off_rate[0] == pytest.approx(rate_n[0], rel=1e-5)
        assert off_rate[1] == pytest.approx(rate_n[1], rel=1e-5)

    def test_off_trajectory_draws_inside_the_widened_box(self, tmp_path):
        tr = self._trained(tmp_path, rate_box_min=200.0, tstar_box_max=0.30)
        assert float(tr._off_edot.min()) < 964.0   # below every test
        assert float(tr._off_Tstar.max()) > 0.10   # above the campaign

    def test_partial_override_derives_the_other_edge(self, tmp_path):
        tr = self._trained(tmp_path, rate_box_min=200.0)
        lo, hi = tr.network.get_normalization()[1]
        assert lo == pytest.approx(200.0, rel=1e-4)
        assert hi == pytest.approx(3000.0, rel=1e-4)   # derived

    def test_none_reproduces_the_derived_envelope(self, tmp_path):
        tr = self._trained(tmp_path)
        assert tr.network.get_normalization()[1] == (
            pytest.approx(1000.0, rel=1e-4), pytest.approx(3000.0, rel=1e-4))

    def test_reference_rate_still_comes_from_the_dataset(self, tmp_path):
        tr = self._trained(tmp_path)
        assert tr.edot_ref == pytest.approx(self._ds().edot_ref)
        assert tr.network.anchor_edot_ref == pytest.approx(self._ds().edot_ref)
        assert tr.parameter_layer.edot_ref == pytest.approx(self._ds().edot_ref)

    def test_config_carries_no_reference_rate_field(self):
        # It belongs to the bounds card; the run links the card instead.
        assert not hasattr(TrainingConfig(), "edot_ref")


class TestInputDomainValidation:
    """``TrainingConfig.__post_init__`` rejects an unusable input domain."""

    def _cfg(self, **over):
        return TrainingConfig(
            max_epochs=4, phase1_epochs=1, phase2_start=1, phase3_start=2,
            **over,
        )

    @pytest.mark.parametrize(
        "field", ["eps_box_max", "rate_box_min", "rate_box_max", "tstar_box_max"],
    )
    @pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
    def test_positive_only_edges_reject_zero_and_worse(self, field, bad):
        with pytest.raises(ValueError, match="finite positive"):
            self._cfg(**{field: bad})

    @pytest.mark.parametrize("field", ["eps_box_min", "tstar_box_min"])
    def test_dimensionless_floors_accept_zero(self, field):
        # T* = 0 is the room-temperature start of every SHPB pulse, and a
        # strain floor of 0 is the untouched specimen.  Both are authorable.
        assert getattr(self._cfg(**{field: 0.0}), field) == 0.0

    @pytest.mark.parametrize("field", ["eps_box_min", "tstar_box_min"])
    @pytest.mark.parametrize("bad", [-5.0, float("nan")])
    def test_dimensionless_floors_still_reject_negatives(self, field, bad):
        with pytest.raises(ValueError, match="finite non-negative"):
            self._cfg(**{field: bad})

    @pytest.mark.parametrize("lo,hi", [
        ("eps_box_min", "eps_box_max"),
        ("rate_box_min", "rate_box_max"),
        ("tstar_box_min", "tstar_box_max"),
    ])
    def test_inverted_box_rejected(self, lo, hi):
        with pytest.raises(ValueError, match="must be <"):
            self._cfg(**{lo: 3.0, hi: 1.0})

    @pytest.mark.parametrize("lo,hi", [
        ("eps_box_min", "eps_box_max"),
        ("rate_box_min", "rate_box_max"),
        ("tstar_box_min", "tstar_box_max"),
    ])
    def test_equal_edges_rejected(self, lo, hi):
        with pytest.raises(ValueError, match="must be <"):
            self._cfg(**{lo: 2.0, hi: 2.0})

    def test_helper_rejects_an_inverted_rate_box_directly(self):
        # Notebook and test callers reach _sustained_rate_box without going
        # through config validation.
        with pytest.raises(ValueError, match="must be <"):
            _sustained_rate_box([_make_test(1000.0)], box_min=9.0, box_max=1.0)
