"""Tests for the SHPB forward solve: strain measure and stress sources.

The strain measure is pinned against a case with a closed-form answer.  A
specimen with almost no strength under a constant incident strain
``eps_i`` is closed by the bars at ``2 c eps_i``, so its length is
``L0 - 2 c eps_i t``.  Engineering strain is then linear in time and true
strain is ``-ln(1 - 2 c eps_i t / L0)``.  Up to v0.1.0 the solver reported
the linear one and read the flow stress with it.
"""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from dynamat.models.calibration.pinn.forward.inputs import (
    BarConfig, MaterialProperties, MeasuredPulse, SpecimenGeometry, StrikerPulse,
)
from dynamat.models.calibration.pinn.forward.solver import (
    NetworkStress, shpb_predict,
)
from dynamat.models.constitutive import JOHNSON_COOK, FlowLaw, ModelContext

BAR = BarConfig(wave_speed=5000.0, elastic_modulus=200e9, area=7.0e-5,
                density=8000.0)
SPECIMEN = SpecimenGeometry(height=6.0e-3, area=3.0e-5)
MATERIAL = MaterialProperties(density=7900.0, specific_heat=500.0,
                              melting_point=1700.0, elastic_modulus=193000.0)
EPS_I = 1.5e-3
T_END = 100e-6
CLOSURE_RATE = 2 * BAR.wave_speed * EPS_I / SPECIMEN.height   # 2500 /s


class ConstantStress:
    """Flow stress fixed at *sigma* MPa; records the states it is read at."""

    def __init__(self, sigma: float) -> None:
        self.sigma = sigma
        self.states: list[tuple[float, float, float]] = []

    def at_point(self, eps, edot, Tstar):
        self.states.append((eps, edot, Tstar))
        return self.sigma

    def at_points(self, eps, edot, Tstar):
        return np.full(np.shape(eps), self.sigma)


def _solve(source, **kwargs):
    pulse = MeasuredPulse(time=np.array([0.0, T_END]),
                          strain=np.array([EPS_I, EPS_I]))
    return shpb_predict(source, BAR, SPECIMEN, MATERIAL, measured_pulse=pulse,
                        t_span=(0.0, T_END), n_eval=200, **kwargs)


class TestStrainMeasure:
    @pytest.fixture(scope="class")
    def soft(self):
        source = ConstantStress(1e-3)
        return source, _solve(source)

    def test_reports_true_strain(self, soft):
        _, res = soft
        np.testing.assert_allclose(
            res.strain, -np.log(1 - CLOSURE_RATE * res.time),
            rtol=1e-4, atol=1e-7,
        )

    def test_engineering_strain_is_the_bar_closure(self, soft):
        _, res = soft
        np.testing.assert_allclose(
            res.engineering_strain, CLOSURE_RATE * res.time,
            rtol=1e-4, atol=1e-7,
        )

    def test_reports_true_strain_rate(self, soft):
        _, res = soft
        np.testing.assert_allclose(
            res.strain_rate, CLOSURE_RATE * np.exp(res.strain), rtol=1e-4,
        )

    def test_the_source_is_read_at_true_strain_and_true_rate(self, soft):
        source, _ = soft
        eps, edot, _ = np.array(source.states[200:]).T
        assert eps.max() == pytest.approx(
            -math.log(1 - CLOSURE_RATE * T_END), rel=1e-3)
        np.testing.assert_allclose(edot, CLOSURE_RATE * np.exp(eps), rtol=5e-3)


class TestForceBalance:
    def test_transmitted_force_uses_the_current_area(self):
        res = _solve(ConstantStress(400.0))
        force = res.stress * 1e6 * SPECIMEN.area * np.exp(res.strain)
        np.testing.assert_allclose(
            res.transmitted, force / (BAR.elastic_modulus * BAR.area), rtol=1e-9)

    def test_engineering_stress_is_force_over_the_original_area(self):
        res = _solve(ConstantStress(400.0))
        force = res.transmitted * BAR.elastic_modulus * BAR.area
        np.testing.assert_allclose(
            res.engineering_stress * 1e6, force / SPECIMEN.area, rtol=1e-9)

    def test_heating_is_the_plastic_work(self):
        """beta * integral(sigma d eps) / (rho Cp dT) at constant stress."""
        res = _solve(ConstantStress(400.0))
        dT = MATERIAL.melting_point - MATERIAL.T_room
        work = 400e6 * res.strain[-1]
        expected = MATERIAL.beta * work / (
            MATERIAL.density * MATERIAL.specific_heat * dT)
        assert res.T_star[-1] == pytest.approx(expected, rel=0.01)


class TestStressSources:
    def test_a_network_and_its_wrapper_give_the_same_solve(self):
        torch = pytest.importorskip("torch")
        from dynamat.models.calibration.pinn.core.network import SeparableNetwork

        torch.manual_seed(1234)
        net = SeparableNetwork(branch_dims=(8, 8), coupling_dims=(8,),
                               activation="silu", output_activation="softplus")
        net.set_normalization(eps_range=(0.0, 0.5), edot_range=(1.0, 5000.0),
                              Tstar_range=(0.0, 0.5))
        net.eval()
        np.testing.assert_array_equal(
            _solve(net).strain, _solve(NetworkStress(net)).strain)

    def test_a_stronger_card_strains_less(self):
        theta = {"A": 500.0, "B": 1000.0, "n": 0.6, "C": 0.05, "m": 1.0}
        ctx = ModelContext(edot_ref=1000.0)
        weak = FlowLaw(JOHNSON_COOK, theta, ctx)
        strong = FlowLaw(JOHNSON_COOK, theta | {"A": 800.0}, ctx)
        pulse = StrikerPulse(v_striker=20.0, L_striker=0.3,
                             bar_wave_speed=BAR.wave_speed)
        peak = [
            shpb_predict(s, BAR, SPECIMEN, MATERIAL, striker_pulse=pulse,
                         n_eval=200).strain.max()
            for s in (weak, strong)
        ]
        assert 0.0 < peak[1] < peak[0]

    def test_a_card_solves_without_torch(self):
        code = (
            "import sys; sys.modules['torch'] = None\n"
            "from dynamat.models.calibration.pinn.forward.inputs import *\n"
            "from dynamat.models.calibration.pinn.forward.solver import shpb_predict\n"
            "from dynamat.models.constitutive import FlowLaw, JOHNSON_COOK\n"
            "law = FlowLaw(JOHNSON_COOK, dict(A=500., B=1000., n=.6, C=0., m=1.))\n"
            "r = shpb_predict(law, BarConfig(5000., 200e9, 7e-5, 8000.),\n"
            "    SpecimenGeometry(6e-3, 3e-5), MaterialProperties(7900., 500., 1700.),\n"
            "    striker_pulse=StrikerPulse(20., .3, 5000.), n_eval=50)\n"
            "assert r.strain[-1] > 0.01\n"
        )
        done = subprocess.run([sys.executable, "-c", code],
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr


class TestPulseSource:
    def test_neither_is_refused(self):
        with pytest.raises(ValueError, match="requires a pulse source"):
            shpb_predict(ConstantStress(1.0), BAR, SPECIMEN, MATERIAL)

    def test_both_are_refused(self):
        with pytest.raises(ValueError, match="Pass only one"):
            _solve(ConstantStress(1.0),
                   striker_pulse=StrikerPulse(20.0, 0.3, BAR.wave_speed))
