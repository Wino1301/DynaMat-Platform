"""Tests for dynamat.models.calibration.pinn.core.config.

``TrainingConfig`` is the single-source-of-truth hyperparameter
dataclass for the PINN trainer.  ``__post_init__`` is the
authoritative gate against common authoring mistakes — degenerate
phase ordering, inverted LR ranges, out-of-band ``ema_alpha``,
empty architecture tuples, bad collocation fractions, unknown
optimizer choices, and malformed sigmoid corridors.

Validates that:
- Default-constructed ``TrainingConfig`` validates and exposes the
  documented architecture / curriculum / optimizer / loss-weight
  defaults.
- ``__post_init__`` raises ``ValueError`` for every documented
  invariant violation:
  - phase ordering broken in any of 4 ways.
  - ``lr_initial < lr_final`` (cosine annealing direction backward).
  - ``constitutive_lr < constitutive_lr_final``.
  - ``ema_alpha`` outside ``(0, 1]``.
  - empty ``branch_dims`` tuple.
  - empty ``coupling_dims`` tuple (must be either non-empty or None).
  - ``collocation_early_frac`` outside ``[0, 1]``.
  - ``constitutive_optimizer`` not in ``{"sgd", "adam"}``.
  - ``off_trajectory_form`` not in ``{"value", "scaling"}``, or the
    scaling form with fewer than 2 off-trajectory points (no pair).
  - ``sigmoid_corridor`` not a 2-tuple.
  - ``sigmoid_corridor`` violates ``0 < low < high < 1``.
- ``coupling_dims=None`` is accepted (documented "disable coupling"
  semantics).
- The checkpoint-selection rules (``phase1_thermal_ratio_limit``,
  ``clean_*``) default to the trainer's former constants and reject
  values the probe or the check cannot use.
"""

from __future__ import annotations

import pytest

from dynamat.models.calibration.pinn.core.config import TrainingConfig


# ============================================================================
# Default-constructed
# ============================================================================

class TestDefaultsValidate:

    def test_default_construct_succeeds(self):
        TrainingConfig()

    def test_default_branch_dims(self):
        cfg = TrainingConfig()
        assert cfg.branch_dims == (16, 16)

    def test_default_coupling_dims(self):
        cfg = TrainingConfig()
        assert cfg.coupling_dims == (16, 16)

    def test_default_activation_silu(self):
        cfg = TrainingConfig()
        assert cfg.activation == "silu"

    def test_default_output_activation_softplus(self):
        cfg = TrainingConfig()
        assert cfg.output_activation == "softplus"

    def test_default_jc_optimizer_sgd(self):
        cfg = TrainingConfig()
        assert cfg.constitutive_optimizer == "sgd"

    def test_default_seed_42(self):
        cfg = TrainingConfig()
        assert cfg.seed == 42

    def test_default_sigmoid_corridor(self):
        cfg = TrainingConfig()
        assert cfg.sigmoid_corridor == (0.10, 0.90)


# ============================================================================
# Phase ordering
# ============================================================================

class TestPhaseOrderingValidation:
    """0 <= phase1_epochs <= phase2_start < phase3_start <= max_epochs."""

    def test_negative_phase1_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(phase1_epochs=-10)

    def test_phase2_before_phase1_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(phase1_epochs=500, phase2_start=400)

    def test_phase3_not_strictly_after_phase2_raises(self):
        # phase3_start must be strictly greater than phase2_start.
        with pytest.raises(ValueError):
            TrainingConfig(phase2_start=500, phase3_start=500)

    def test_max_epochs_before_phase3_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(phase3_start=3000, max_epochs=2000)

    def test_phase1_equals_phase2_accepted(self):
        # The typical setup: phase2_start == phase1_epochs.
        TrainingConfig(phase1_epochs=500, phase2_start=500)


# ============================================================================
# LR ranges
# ============================================================================

class TestLearningRateValidation:

    def test_lr_initial_below_lr_final_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(lr_initial=1e-5, lr_final=1e-3)

    def test_jc_lr_below_jc_lr_final_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(constitutive_lr=1e-4, constitutive_lr_final=1e-1)

    def test_equal_lr_bounds_accepted(self):
        # Boundary: no cosine annealing (constant LR), but valid.
        TrainingConfig(lr_initial=1e-3, lr_final=1e-3)


# ============================================================================
# Collocation point counts
# ============================================================================

class TestCollocationPointCounts:
    """Both counts are whole numbers of at least one.

    The physics loss is a mean over the points, so an empty set is NaN.
    """

    @pytest.mark.parametrize("name", ["on_trajectory_n_points", "off_trajectory_n_points"])
    @pytest.mark.parametrize("value", [0, -5, 0.8, 1000.0, True])
    def test_not_a_positive_int_raises(self, name, value):
        with pytest.raises(ValueError, match=name):
            TrainingConfig(**{name: value})

    def test_default_gives_the_ss316_baselines_25000_per_test(self):
        assert TrainingConfig().on_trajectory_n_points == 22 * 25_000


class TestOffTrajectoryForm:
    """Value matching is the default; the scaling form needs whole pairs."""

    def test_default_is_value(self):
        assert TrainingConfig().off_trajectory_form == "value"

    def test_scaling_accepted(self):
        TrainingConfig(off_trajectory_form="scaling")

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="off_trajectory_form"):
            TrainingConfig(off_trajectory_form="shape")

    def test_scaling_with_one_point_raises(self):
        with pytest.raises(ValueError, match="pairs"):
            TrainingConfig(off_trajectory_form="scaling", off_trajectory_n_points=1)

    def test_value_with_one_point_still_accepted(self):
        TrainingConfig(off_trajectory_form="value", off_trajectory_n_points=1)


# ============================================================================
# EMA alpha range
# ============================================================================

class TestEmaAlphaValidation:

    def test_zero_ema_alpha_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(ema_alpha=0.0)

    def test_above_one_ema_alpha_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(ema_alpha=1.5)

    def test_one_ema_alpha_accepted(self):
        # Upper boundary is inclusive (alpha=1 means "no smoothing").
        TrainingConfig(ema_alpha=1.0)


# ============================================================================
# Architecture tuples
# ============================================================================

class TestArchitectureValidation:

    def test_empty_branch_dims_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(branch_dims=())

    def test_empty_coupling_dims_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(coupling_dims=())

    def test_none_coupling_dims_accepted(self):
        TrainingConfig(coupling_dims=None)

    def test_non_default_coupling_dims_accepted(self):
        cfg = TrainingConfig(coupling_dims=(8, 8, 8))
        assert cfg.coupling_dims == (8, 8, 8)


# ============================================================================
# Collocation early frac
# ============================================================================

class TestCollocationEarlyFracValidation:

    def test_negative_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(collocation_early_frac=-0.1)

    def test_above_one_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(collocation_early_frac=1.5)

    def test_zero_accepted(self):
        TrainingConfig(collocation_early_frac=0.0)

    def test_one_accepted(self):
        TrainingConfig(collocation_early_frac=1.0)


# ============================================================================
# jc_optimizer choice
# ============================================================================

class TestJcOptimizerValidation:

    def test_adam_accepted(self):
        TrainingConfig(constitutive_optimizer="adam")

    def test_sgd_accepted(self):
        TrainingConfig(constitutive_optimizer="sgd")

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(constitutive_optimizer="lbfgs")


# ============================================================================
# Sigmoid corridor
# ============================================================================

class TestSigmoidCorridorValidation:

    def test_not_tuple_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=[0.1, 0.9])

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=(0.1, 0.5, 0.9))

    def test_zero_lower_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=(0.0, 0.9))

    def test_one_upper_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=(0.1, 1.0))

    def test_inverted_bounds_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=(0.9, 0.1))

    def test_equal_bounds_raises(self):
        with pytest.raises(ValueError):
            TrainingConfig(sigmoid_corridor=(0.5, 0.5))

    def test_canonical_corridor_accepted(self):
        cfg = TrainingConfig(sigmoid_corridor=(0.05, 0.95))
        assert cfg.sigmoid_corridor == (0.05, 0.95)


class TestCheckpointSelectionRules:
    """The best_clean probe's rules and the Phase-1 limit.

    Fields so each run records what it was judged by; their defaults
    are the module constants the trainer used before they were fields.
    """

    def test_defaults_are_the_module_constants(self):
        from dynamat.models.calibration.pinn.core import config as config_mod
        from dynamat.models.calibration.pinn.core import training as training_mod
        cfg = TrainingConfig()
        assert cfg.phase1_thermal_ratio_limit == config_mod.PHASE1_THERMAL_RATIO_LIMIT == 3.0
        assert (cfg.clean_probe_strains, cfg.clean_probe_rates) == (6, 8)
        assert cfg.clean_probe_strain_floor == 0.02
        assert cfg.clean_mono_tol_mpa == 1e-3
        assert cfg.clean_min_spread == 0.02
        assert cfg.clean_spread_strain == 0.10
        # The gate and older callers import the names from training.
        assert training_mod.PHASE1_THERMAL_RATIO_LIMIT == cfg.phase1_thermal_ratio_limit
        assert training_mod._CLEAN_MIN_SPREAD == cfg.clean_min_spread

    def test_stop_is_off_by_default(self):
        assert TrainingConfig().stop_at_phase1_swap is False

    def test_no_limit_means_not_checked(self):
        assert TrainingConfig(phase1_thermal_ratio_limit=None).phase1_thermal_ratio_limit is None

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("inf"), float("nan")])
    def test_bad_limit_raises(self, bad):
        with pytest.raises(ValueError, match="phase1_thermal_ratio_limit"):
            TrainingConfig(phase1_thermal_ratio_limit=bad)

    @pytest.mark.parametrize("field, bad", [
        ("clean_probe_strains", 0), ("clean_probe_rates", 1),
        ("clean_probe_rates", 2.0), ("clean_probe_strains", True),
    ])
    def test_bad_probe_count_raises(self, field, bad):
        with pytest.raises(ValueError, match=field):
            TrainingConfig(**{field: bad})

    @pytest.mark.parametrize("field", [
        "clean_probe_strain_floor", "clean_mono_tol_mpa",
        "clean_min_spread", "clean_spread_strain",
    ])
    @pytest.mark.parametrize("bad", [-0.01, float("nan")])
    def test_bad_probe_value_raises(self, field, bad):
        with pytest.raises(ValueError, match=field):
            TrainingConfig(**{field: bad})
