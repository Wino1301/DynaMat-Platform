"""Tests for dynamat.models.calibration.pinn.core._schedules.

Pure-function family for the JC-PINN 3-phase curriculum.  Given
(epoch, [phase], config) these compute the per-epoch phase tag,
lambda weights, and learning rates that drive the curriculum.

Validates that:
- ``get_phase`` returns 1 / 2 / 3 according to the documented
  boundaries (``< phase1_epochs`` → 1, ``< phase3_start`` → 2,
  otherwise 3).
- Boundary cases: epoch == phase1_epochs is Phase 2 (strict ``<``);
  epoch == phase3_start is Phase 3.
- ``get_lambdas`` Phase 1: only ``data`` active (``data=1.0``;
  every other weight is 0).
- ``get_lambdas`` Phase 2: linear ramp 0→λ_full across
  ``[phase2_start, phase3_start)`` for ``phys`` / ``jc_direct`` /
  ``phys_off``; ``bound`` constant at ``config.lambda_bound``.
- ``get_lambdas`` Phase 3: all four configurable lambdas at full
  strength.
- ``get_lr`` constant ``lr_initial`` in Phases 1-2; cosine annealed
  from ``lr_initial`` to ``lr_final`` across Phase 3.
- ``get_lr`` cosine endpoints: at phase3_start returns ``lr_initial``;
  at max_epochs returns ``lr_final``.
- ``get_model_lr`` mirrors ``get_lr`` with the constitutive LR bounds
  (``constitutive_lr`` → ``constitutive_lr_final``).
- ``lambda_data = 1.0`` invariant across all phases (documented in
  the source — not configurable in ``TrainingConfig``).
"""

from __future__ import annotations

import math

import pytest

from dynamat.models.calibration.pinn.core._schedules import (
    get_model_lr,
    get_lambdas,
    get_lr,
    get_phase,
)
from dynamat.models.calibration.pinn.core.config import TrainingConfig


@pytest.fixture
def cfg():
    return TrainingConfig(
        phase1_epochs=500,
        phase2_start=500,
        phase3_start=2000,
        max_epochs=5000,
        lr_initial=1e-3,
        lr_final=1e-5,
        constitutive_lr=1e-1,
        constitutive_lr_final=1e-4,
        lambda_phys=0.3,
        lambda_constitutive_direct=1.0,
        lambda_phys_off=0.1,
        lambda_bound=1.0,
    )


# ============================================================================
# get_phase
# ============================================================================

class TestGetPhase:

    def test_epoch_zero_is_phase_1(self, cfg):
        assert get_phase(0, cfg) == 1

    def test_just_before_phase1_end_is_phase_1(self, cfg):
        assert get_phase(499, cfg) == 1

    def test_phase1_boundary_is_phase_2(self, cfg):
        # phase1_epochs = 500; strict < means epoch=500 is Phase 2.
        assert get_phase(500, cfg) == 2

    def test_middle_of_phase2_is_phase_2(self, cfg):
        assert get_phase(1000, cfg) == 2

    def test_phase3_boundary_is_phase_3(self, cfg):
        assert get_phase(2000, cfg) == 3

    def test_max_epochs_minus_one_is_phase_3(self, cfg):
        assert get_phase(4999, cfg) == 3


# ============================================================================
# get_lambdas
# ============================================================================

class TestGetLambdas:

    def test_phase_1_only_data_active(self, cfg):
        lam = get_lambdas(epoch=0, phase=1, config=cfg)
        assert lam["data"] == 1.0
        for k in ("phys", "jc_direct", "phys_off", "bound"):
            assert lam[k] == 0.0

    def test_phase_2_start_ramp_at_zero(self, cfg):
        # At phase2_start the ramp progress is 0 → all configurable
        # weights still 0 (except bound which jumps to constant).
        lam = get_lambdas(epoch=cfg.phase2_start, phase=2, config=cfg)
        assert lam["phys"] == 0.0
        assert lam["jc_direct"] == 0.0
        assert lam["phys_off"] == 0.0
        assert lam["bound"] == cfg.lambda_bound

    def test_phase_2_midway_ramp(self, cfg):
        # Midway through Phase 2 -> half of full λ.
        mid = (cfg.phase2_start + cfg.phase3_start) // 2
        lam = get_lambdas(epoch=mid, phase=2, config=cfg)
        # Ramp fraction = 0.5.
        assert lam["phys"] == pytest.approx(0.5 * cfg.lambda_phys, rel=1e-9)
        assert lam["jc_direct"] == pytest.approx(
            0.5 * cfg.lambda_constitutive_direct, rel=1e-9,
        )
        assert lam["phys_off"] == pytest.approx(
            0.5 * cfg.lambda_phys_off, rel=1e-9,
        )

    def test_phase_3_full_strength(self, cfg):
        lam = get_lambdas(epoch=cfg.phase3_start, phase=3, config=cfg)
        assert lam["data"] == 1.0
        assert lam["phys"] == pytest.approx(cfg.lambda_phys, rel=1e-9)
        assert lam["jc_direct"] == pytest.approx(cfg.lambda_constitutive_direct, rel=1e-9)
        assert lam["phys_off"] == pytest.approx(cfg.lambda_phys_off, rel=1e-9)
        assert lam["bound"] == cfg.lambda_bound

    def test_data_lambda_always_one(self, cfg):
        for phase in (1, 2, 3):
            lam = get_lambdas(epoch=cfg.phase2_start, phase=phase, config=cfg)
            assert lam["data"] == 1.0

    def test_ramp_progress_clamped_at_one(self, cfg):
        # epoch past phase3_start under phase=2 — should clamp to full λ.
        lam = get_lambdas(epoch=cfg.phase3_start + 100, phase=2, config=cfg)
        assert lam["phys"] == pytest.approx(cfg.lambda_phys, rel=1e-9)


# ============================================================================
# get_lr
# ============================================================================

class TestGetLR:

    def test_phase_1_constant_at_lr_initial(self, cfg):
        assert get_lr(epoch=0, phase=1, config=cfg) == cfg.lr_initial
        assert get_lr(epoch=499, phase=1, config=cfg) == cfg.lr_initial

    def test_phase_2_constant_at_lr_initial(self, cfg):
        assert get_lr(epoch=cfg.phase2_start, phase=2, config=cfg) == cfg.lr_initial
        assert get_lr(epoch=cfg.phase3_start - 1, phase=2, config=cfg) == cfg.lr_initial

    def test_phase_3_start_returns_lr_initial(self, cfg):
        # cos(0) = 1 -> decay = 1 -> lr = lr_initial.
        assert get_lr(
            epoch=cfg.phase3_start, phase=3, config=cfg,
        ) == pytest.approx(cfg.lr_initial, rel=1e-9)

    def test_phase_3_end_returns_lr_final(self, cfg):
        # cos(pi) = -1 -> decay = 0 -> lr = lr_final.
        # max_epochs is the END of Phase 3; phase3_epoch = max_epochs - phase3_start.
        # cos(pi * (max - p3) / (max - p3)) = cos(pi) = -1.
        assert get_lr(
            epoch=cfg.max_epochs, phase=3, config=cfg,
        ) == pytest.approx(cfg.lr_final, rel=1e-9)

    def test_phase_3_midpoint(self, cfg):
        # Midpoint cosine: cos(pi/2) = 0 -> decay = 0.5 -> lr = average.
        mid = cfg.phase3_start + (cfg.max_epochs - cfg.phase3_start) // 2
        # Build the expected value using the same formula.
        progress = (mid - cfg.phase3_start) / (cfg.max_epochs - cfg.phase3_start)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        expected = cfg.lr_final + (cfg.lr_initial - cfg.lr_final) * cosine
        assert get_lr(epoch=mid, phase=3, config=cfg) == pytest.approx(
            expected, rel=1e-9,
        )


# ============================================================================
# get_model_lr
# ============================================================================

class TestGetJcLR:
    """Mirror ``get_lr`` with the JC LR bounds."""

    def test_phase_1_constant_at_jc_lr(self, cfg):
        assert get_model_lr(epoch=0, phase=1, config=cfg) == cfg.constitutive_lr

    def test_phase_2_constant_at_jc_lr(self, cfg):
        assert get_model_lr(
            epoch=cfg.phase2_start, phase=2, config=cfg,
        ) == cfg.constitutive_lr

    def test_phase_3_start_returns_jc_lr(self, cfg):
        assert get_model_lr(
            epoch=cfg.phase3_start, phase=3, config=cfg,
        ) == pytest.approx(cfg.constitutive_lr, rel=1e-9)

    def test_phase_3_end_returns_jc_lr_final(self, cfg):
        assert get_model_lr(
            epoch=cfg.max_epochs, phase=3, config=cfg,
        ) == pytest.approx(cfg.constitutive_lr_final, rel=1e-9)

    def test_independent_of_nn_lr(self, cfg):
        # Different bounds + symbol separation: at the same epoch the
        # NN LR and JC LR should differ.
        mid = cfg.phase3_start + (cfg.max_epochs - cfg.phase3_start) // 2
        nn_lr = get_lr(epoch=mid, phase=3, config=cfg)
        jc_lr = get_model_lr(epoch=mid, phase=3, config=cfg)
        assert nn_lr != jc_lr
