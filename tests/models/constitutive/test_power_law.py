"""Tests for :class:`PowerLaw`, the stress source read from the catalog."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dynamat.models.constitutive import (
    JOHNSON_COOK, FlowLaw, ModelContext, PowerLaw, StressSource, available_models,
)

LAW = PowerLaw(300.0, 1000.0, 0.5)


def test_is_a_stress_source():
    assert isinstance(LAW, StressSource)


def test_point_value_by_hand():
    assert LAW.at_point(0.04, 1000.0, 0.0) == pytest.approx(500.0)
    assert type(LAW.at_point(0.04, 1000.0, 0.0)) is float


def test_starts_at_the_yield_strength():
    """Also for the small negative strain an ODE step can try."""
    assert LAW.at_point(0.0, 1000.0, 0.0) == LAW.at_point(-1e-9, 1000.0, 0.0) == 300.0


def test_rate_and_temperature_have_no_effect():
    assert LAW.at_point(0.1, 1e-3, 0.0) == LAW.at_point(0.1, 1e4, 0.5)


def test_points_take_the_broadcast_shape():
    strains = np.array([0.0, 0.04, 0.09])
    np.testing.assert_allclose(LAW.at_points(strains, 1e3, 0.0), [300.0, 500.0, 600.0])
    assert LAW.at_points(0.04, np.ones(4), 0.0).shape == (4,)


def test_is_the_johnson_cook_strain_term():
    """Why one ontology property serves K and B."""
    jc = FlowLaw(JOHNSON_COOK, {"A": 300.0, "B": 1000.0, "n": 0.5, "C": 0.0, "m": 1.0},
                 ModelContext(edot_ref=1000.0))
    strains = np.linspace(0.01, 0.5, 20)
    np.testing.assert_allclose(LAW.at_points(strains, 1000.0, 0.0),
                               jc.at_points(strains, 1000.0, 0.0))


def test_perfect_plasticity_is_allowed():
    assert PowerLaw(300.0, 0.0, 1.0).at_point(0.2, 1.0, 0.0) == 300.0


@pytest.mark.parametrize("values", [
    (0.0, 1000.0, 0.5), (300.0, -1.0, 0.5), (300.0, 1000.0, 0.0),
    (math.nan, 1000.0, 0.5), (300.0, math.nan, 0.5), (300.0, 1000.0, math.nan),
])
def test_refuses_values_outside_the_law(values):
    with pytest.raises(ValueError, match="a power law needs"):
        PowerLaw(*values)


def test_is_not_offered_for_calibration():
    assert not any("power" in key for key in available_models())
