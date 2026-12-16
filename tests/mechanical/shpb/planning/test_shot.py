"""Tests for dynamat.mechanical.shpb.planning.shot.

Whatever quantity a plan starts from, the same shot must come out.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest

from dynamat.mechanical.shpb.core.incident_pulse import trap_share
from dynamat.mechanical.shpb.planning import LaunchCurve, PulseRamps, ShotSetup, plan_shot
from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties, SpecimenGeometry,
)
from dynamat.models.constitutive import (
    JOHNSON_COOK, FlowLaw, ModelContext, PowerLaw,
)

JC = FlowLaw(JOHNSON_COOK, {"A": 300.0, "B": 1100.0, "n": 0.6, "C": 0.05, "m": 1.0},
             ModelContext(edot_ref=1000.0, T_room=293.0, T_melt=1648.0))
LAUNCH = LaunchCurve(scale=1.0e-3, offset=3.0e4, striker_length=0.3048, spread=0.02,
                     pressure_range=(1e5, 5e5), n_shots=20, basis="striker")
SETUP = ShotSetup(
    bar=BarConfig(wave_speed=4924.0, elastic_modulus=200e9, area=7.1256e-5, density=8082.5),
    striker_length=0.3048,
    specimen=SpecimenGeometry(height=6.35e-3, area=3.1669e-5),
    material=MaterialProperties(density=7944.0, specific_heat=500.0,
                                melting_point=1648.0, elastic_modulus=193000.0),
    source=JC, ramps=PulseRamps(30e-6, 45e-6), launch=LAUNCH, bar_yield=1.5e9,
)


@pytest.fixture(scope="module")
def shot():
    return plan_shot(SETUP, "velocity", 25.0)


class TestTargets:
    def test_closed_forms(self, shot):
        assert shot.incident_stress == pytest.approx(0.5 * 8082.5 * 4924.0 * 25.0)
        assert shot.applied_stress == pytest.approx(
            shot.incident_stress * 7.1256 / 3.1669)
        assert LAUNCH.velocity(shot.pressure) == pytest.approx(25.0)

    @pytest.mark.parametrize("target, read", [
        ("pressure", lambda s: s.pressure),
        ("incident_stress", lambda s: s.incident_stress),
        ("applied_stress", lambda s: s.applied_stress),
        ("strain", lambda s: s.peak_strain),
        ("trap_gap", lambda s: s.travel.to_fall),
    ])
    def test_any_start_gives_the_same_shot(self, shot, target, read):
        again = plan_shot(SETUP, target, read(shot))
        assert again.velocity == pytest.approx(25.0, abs=0.03)
        assert again.peak_strain == pytest.approx(shot.peak_strain, rel=5e-3)
        assert again.peak_stress == pytest.approx(shot.peak_stress, rel=5e-3)

    def test_response_is_plausible(self, shot):
        """The specimen carries its flow stress, not the applied stress."""
        assert 0.05 < shot.peak_strain < 0.25
        assert 300.0 < shot.peak_stress < shot.applied_stress / 1e6
        assert shot.response.strain_rate.mean() < shot.strain_rate < shot.response.strain_rate.max()
        assert shot.warnings == ()

    @pytest.mark.parametrize("target, value, match", [
        ("force", 1.0, "unknown target"),
        ("velocity", 0.0, "must be positive"),
        ("strain", -0.1, "must be positive"),
        ("velocity", float("nan"), "must be positive"),
        ("pressure", 2.0e4, "too low to move"),
        ("strain", 3.0, "no striker velocity"),
    ])
    def test_refusals(self, target, value, match):
        with pytest.raises(ValueError, match=match):
            plan_shot(SETUP, target, value)


class TestClosedTrap:
    SETUP = replace(SETUP, pulse_share=trap_share("dyn:MomentumTrap_Full"))

    def test_the_bar_gets_two_thirds(self, shot):
        closed = plan_shot(self.SETUP, "velocity", 25.0)
        assert closed.incident_stress == pytest.approx(shot.incident_stress * 2 / 3)
        assert closed.response.incident.max() == pytest.approx(
            shot.response.incident.max() * 2 / 3, rel=1e-3)
        assert closed.peak_strain < shot.peak_strain

    def test_the_same_response_needs_a_faster_striker(self, shot):
        for target, value in (("incident_stress", shot.incident_stress),
                              ("strain", shot.peak_strain)):
            assert plan_shot(self.SETUP, target, value).velocity == pytest.approx(37.5, abs=0.05)


class TestWithoutALaunchRecord:
    SETUP = replace(SETUP, launch=None)

    def test_pressure_is_unknown(self):
        shot = plan_shot(self.SETUP, "velocity", 25.0)
        assert shot.pressure is None
        assert any("No launch record" in w for w in shot.warnings)

    def test_cannot_start_from_a_pressure(self):
        with pytest.raises(ValueError, match="no launch record"):
            plan_shot(self.SETUP, "pressure", 3e5)


class TestPowerLaw:
    """A material without a card: the same plan, at room temperature."""

    SETUP = replace(SETUP, source=PowerLaw(300.0, 1100.0, 0.6),
                    material=MaterialProperties.unheated(193000.0))

    def test_plans_without_thermal_data(self):
        shot = plan_shot(self.SETUP, "strain", 0.10)
        assert shot.peak_strain == pytest.approx(0.10, abs=2e-4)
        assert shot.peak_stress == pytest.approx(300.0 + 1100.0 * 0.10 ** 0.6, rel=2e-3)
        assert np.all(shot.response.T_star == 0.0)

    def test_matches_johnson_cook_without_rate_and_heat(self):
        flat = replace(JC, theta={**JC.theta, "C": 0.0})
        jc = plan_shot(replace(self.SETUP, source=flat), "velocity", 25.0)
        power = plan_shot(self.SETUP, "velocity", 25.0)
        assert power.peak_strain == pytest.approx(jc.peak_strain, rel=1e-4)


class TestWarnings:
    @pytest.mark.parametrize("changes, velocity, words", [
        ({"launch": replace(LAUNCH, basis="family")}, 25.0, "too few shots of its own"),
        ({}, 60.0, "outside the recorded range"),
        ({"bar_yield": 400e6}, 25.0, "above the bars' yield"),
        ({"ramps": PulseRamps(150e-6, 150e-6)}, 25.0, "too long for this striker's pulse"),
        ({"specimen": SpecimenGeometry(6.35e-3, 6.9e-5)}, 30.0, "wider than the bars"),
        ({"source": replace(JC, theta={**JC.theta, "A": 5000.0})}, 10.0, "stays elastic"),
    ])
    def test_each(self, changes, velocity, words):
        shot = plan_shot(replace(SETUP, **changes), "velocity", velocity)
        assert [words in w for w in shot.warnings].count(True) == 1, shot.warnings


def test_imports_cold_without_qt():
    """Usable from a notebook or a CLI: no widget module comes with it."""
    code = ("import sys, dynamat.mechanical.shpb.planning; "
            "sys.exit(any(m.startswith('PyQt6.QtWidgets') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


class TestTrapGap:
    def test_bar_end_travel(self, shot):
        assert shot.travel.whole == pytest.approx(25.0 * 0.3048 / 4924.0, rel=1e-3)
        assert 0.8 * shot.travel.whole < shot.travel.to_fall < shot.travel.whole
        assert shot.trap_gap is None

    def test_the_gap_grows_with_the_velocity(self, shot):
        assert SETUP.travel(50.0).to_fall == pytest.approx(2 * shot.travel.to_fall)

    def test_started_from_a_gap(self):
        planned = plan_shot(SETUP, "trap_gap", 1.5e-3)
        assert planned.trap_gap == 1.5e-3
        assert planned.travel.to_fall == pytest.approx(1.5e-3, rel=1e-6)

    def test_a_closed_trap_moves_the_end_less(self, shot):
        closed = plan_shot(replace(SETUP, pulse_share=trap_share("dyn:MomentumTrap_Full")),
                           "velocity", 25.0)
        assert closed.travel.whole == pytest.approx(2 / 3 * shot.travel.whole, rel=1e-6)
