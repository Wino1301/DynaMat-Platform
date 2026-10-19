"""Unit tests for dynamat.ontology.core.precision (the 6-significant-figure rule).

Validates that:
- ``decimals_for`` keeps the spinbox default of 6 decimals for zero,
  non-finite values and values that already show 6 significant figures,
  widens for small magnitudes, and caps at ``MAX_DECIMALS`` (the
  behaviour ``DependencyManager`` had as ``_decimals_for``).
- ``round_significant`` rounds to 6 significant figures at any
  magnitude and leaves zero / non-finite values alone.
- ``round_calculated`` holds a calculated value to ``decimals_for``
  decimals (the form spinbox's value, the headless rule pass's since
  GUI-parity audit D3).
"""

from __future__ import annotations

import math

import pytest

from dynamat.ontology.core.precision import (
    MAX_DECIMALS,
    SIGNIFICANT_FIGURES,
    decimals_for,
    round_calculated,
    round_significant,
)


class TestDecimalsFor:

    @pytest.mark.parametrize("value", [0.0, math.inf, -math.inf, math.nan, 78.539816, 12345.6])
    def test_default_six_decimals(self, value):
        assert decimals_for(value) == SIGNIFICANT_FIGURES

    @pytest.mark.parametrize(("value", "expected"), [
        (0.0123, 7), (7.1842e-8, 13), (-7.1842e-8, 13), (1.016e-5, 10),
    ])
    def test_widens_for_small_values(self, value, expected):
        assert decimals_for(value) == expected

    def test_capped(self):
        assert decimals_for(1e-12) == MAX_DECIMALS


class TestRoundSignificant:

    @pytest.mark.parametrize(("value", "expected"), [
        (0.12617024, 0.12617), (7.184200342e-8, 7.1842e-8), (123456.789, 123457.0),
        (-0.0123456789, -0.0123457), (0.00117809725, 0.0011781),
    ])
    def test_six_significant_figures(self, value, expected):
        assert round_significant(value) == pytest.approx(expected, rel=1e-12)

    @pytest.mark.parametrize("value", [0.0, math.inf])
    def test_zero_and_non_finite_unchanged(self, value):
        assert round_significant(value) == value

    def test_other_precision(self):
        assert round_significant(0.0123456, 3) == pytest.approx(0.0123)


class TestRoundCalculated:

    @pytest.mark.parametrize(("value", "expected"), [
        (0.18460339, 0.184603), (0.0019047834, 0.00190478), (4953.3213456, 4953.321346),
        (914.4, 914.4), (-0.0123456789, -0.0123457),
    ])
    def test_spinbox_decimals(self, value, expected):
        """Six decimals, more for a small value (six significant figures)."""
        assert round_calculated(value) == expected
        assert round_calculated(value) == round(value, decimals_for(value))

    @pytest.mark.parametrize("value", [0.0, math.inf])
    def test_zero_and_non_finite_unchanged(self, value):
        assert round_calculated(value) == value
