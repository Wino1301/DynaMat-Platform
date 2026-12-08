"""Tests for dynamat.mechanical.shpb.planning.launch.

Shots are made from a known ``V² = a (P - P0) / L``, so the fit has an
exact answer, then disturbed the way the records are: outliers, a gun that
drifts, strikers with few shots.
"""

from __future__ import annotations

import numpy as np
import pytest

from dynamat.mechanical.shpb.planning import LaunchShot, fit_launch, typical_ramps
from dynamat.mechanical.shpb.planning import launch as launch_module

SCALE, OFFSET = 1.0e-3, 3.0e4      # about 6.9 per psi and 4.4 psi
LONG, SHORT = 0.4572, 0.3048


def _shots(striker="long", length=LONG, pressures=np.linspace(2e5, 9e5, 12),
           day="2026-01-{:02d}", scale=SCALE, shaper="cu", rise=30e-6, fall=45e-6):
    return [
        LaunchShot(
            test_id=f"{striker}{i:03d}", date=day.format(i % 28 + 1), striker=striker,
            shaper=shaper, pressure=float(p), striker_length=length,
            velocity=float(np.sqrt(scale * (p - OFFSET) / length)),
            rise_time=rise, fall_time=fall,
        )
        for i, p in enumerate(pressures)
    ]


class TestFitLaunch:
    def test_recovers_the_law(self):
        curve = fit_launch(_shots(), "long", LONG)
        assert curve.scale == pytest.approx(SCALE, rel=1e-3)
        assert curve.offset == pytest.approx(OFFSET, rel=1e-2)
        assert (curve.basis, curve.n_shots) == ("striker", 12)
        assert curve.spread < 1e-3

    def test_pressure_and_velocity_are_inverse(self):
        curve = fit_launch(_shots(), "long", LONG)
        assert curve.pressure(curve.velocity(5e5)) == pytest.approx(5e5)

    def test_below_the_offset_the_striker_stays(self):
        assert fit_launch(_shots(), "long", LONG).velocity(0.5 * OFFSET) == 0.0

    def test_range(self):
        curve = fit_launch(_shots(), "long", LONG)
        assert curve.covers(2e5) and curve.covers(9e5)
        assert not curve.covers(1.9e5) and not curve.covers(9.1e5)

    def test_outliers_do_not_move_it(self):
        shots = _shots(pressures=np.linspace(2e5, 9e5, 15))
        for i in (3, 9):
            shots[i] = LaunchShot(**{**vars(shots[i]), "velocity": 1.5 * shots[i].velocity})
        assert fit_launch(shots, "long", LONG).velocity(6e5) == pytest.approx(
            np.sqrt(SCALE * (6e5 - OFFSET) / LONG), rel=0.01)

    def test_follows_the_guns_last_shots(self):
        """A gun 12 % weaker in energy since the last 20 shots."""
        old = _shots(pressures=np.linspace(2e5, 9e5, 40), day="2025-03-{:02d}")
        new = _shots(pressures=np.linspace(3e5, 5e5, launch_module.RECENT_SHOTS),
                     day="2026-11-{:02d}", scale=0.88 * SCALE)
        family = new + old
        now = fit_launch(family, "long", LONG)
        assert now.scale == pytest.approx(0.88 * SCALE, rel=0.02)
        assert now.pressure_range == pytest.approx((3e5, 5e5))
        then = fit_launch(family, "long", LONG, on="2025-03-15")
        assert then.scale == pytest.approx(SCALE, rel=0.02)

    def test_new_striker_takes_the_familys_law(self):
        curve = fit_launch(_shots(), "short", SHORT)
        assert curve.basis == "family"
        assert curve.velocity(5e5) == pytest.approx(
            np.sqrt(SCALE * (5e5 - OFFSET) / SHORT), rel=1e-3)

    def test_spread_of_a_new_striker_counts_how_strikers_differ(self):
        """Two strikers 10 % apart in velocity, each without scatter."""
        family = _shots() + _shots("mid", 0.4, scale=1.21 * SCALE)
        assert fit_launch(family, "short", SHORT).spread > 0.08
        assert fit_launch(family, "long", LONG).spread < 0.02

    def test_too_few_shots(self):
        few = _shots(pressures=np.linspace(2e5, 9e5, launch_module.MIN_FAMILY_SHOTS - 1))
        assert fit_launch(few, "long", LONG) is None
        assert fit_launch([], "long", LONG) is None

    def test_one_pressure_only(self):
        """No range to find ``P0`` from: still right where it was shot."""
        curve = fit_launch(_shots(pressures=[3e5] * 10), "long", LONG)
        assert curve.velocity(3e5) == pytest.approx(
            np.sqrt(SCALE * (3e5 - OFFSET) / LONG), rel=1e-3)


class TestTypicalRamps:
    def test_the_strikers_own(self):
        family = _shots() + _shots("short", SHORT, rise=10e-6, fall=20e-6)
        ramps = typical_ramps(family, "short", "cu")
        assert (ramps.rise_time, ramps.fall_time) == pytest.approx((10e-6, 20e-6))
        assert ramps.n_shots == 12

    def test_the_familys_for_a_new_striker(self):
        assert typical_ramps(_shots(), "short", "cu").rise_time == pytest.approx(30e-6)

    def test_bare_bar_is_a_choice_of_its_own(self):
        family = _shots() + _shots(shaper=None, rise=8e-6)
        assert typical_ramps(family, "long", None).rise_time == pytest.approx(8e-6)

    def test_unknown_shaper(self):
        assert typical_ramps(_shots(), "long", "brass") is None
