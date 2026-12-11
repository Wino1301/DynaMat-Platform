"""Tests for the stress-source interface and the closed-form :class:`FlowLaw`."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from dynamat.models.constitutive import (
    JOHNSON_COOK,
    ZERILLI_ARMSTRONG_FCC,
    FlowLaw,
    ModelContext,
    StressSource,
)

JC = {"A": 500.0, "B": 1000.0, "n": 0.5, "C": 0.1, "m": 1.0}
CTX = ModelContext(edot_ref=1000.0)


class TestFlowLaw:
    def test_is_a_stress_source(self):
        assert isinstance(FlowLaw(JOHNSON_COOK, JC, CTX), StressSource)

    def test_point_value_by_hand(self):
        """(500 + 1000*0.2) * (1 + 0.1*ln 2) * (1 - 0.25) at eps = 0.04."""
        law = FlowLaw(JOHNSON_COOK, JC, CTX)
        expected = 700.0 * (1 + 0.1 * np.log(2.0)) * 0.75
        assert law.at_point(0.04, 2000.0, 0.25) == pytest.approx(expected)

    def test_point_returns_a_plain_float(self):
        assert type(FlowLaw(JOHNSON_COOK, JC, CTX).at_point(0.1, 1e3, 0.0)) is float

    def test_points_match_the_point_by_point_values(self):
        law = FlowLaw(JOHNSON_COOK, JC, CTX)
        eps = np.array([0.01, 0.1, 0.3])
        edot = np.array([500.0, 1000.0, 3000.0])
        Tstar = np.array([0.0, 0.1, 0.2])
        np.testing.assert_allclose(
            law.at_points(eps, edot, Tstar),
            [law.at_point(*p) for p in zip(eps, edot, Tstar)],
        )

    def test_context_reaches_the_model(self):
        """The reference rate scales the rate term, so it must not default."""
        near = FlowLaw(JOHNSON_COOK, JC, ModelContext(edot_ref=1000.0))
        far = FlowLaw(JOHNSON_COOK, JC, ModelContext(edot_ref=1.0))
        assert near.at_point(0.1, 1000.0, 0.0) < far.at_point(0.1, 1000.0, 0.0)

    def test_names_the_missing_parameters(self):
        with pytest.raises(ValueError, match="needs C, m"):
            FlowLaw(JOHNSON_COOK, {"A": 1.0, "B": 1.0, "n": 1.0})

    def test_refuses_another_models_parameters(self):
        with pytest.raises(ValueError, match="needs C1"):
            FlowLaw(ZERILLI_ARMSTRONG_FCC, JC)

    def test_refuses_a_model_without_numpy_backend(self):
        with pytest.raises(ValueError, match="no numpy stress backend"):
            FlowLaw(replace(JOHNSON_COOK, stress_np=None), JC)
