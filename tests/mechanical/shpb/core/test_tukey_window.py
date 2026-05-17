"""Unit tests for dynamat.mechanical.shpb.core.tukey_window.

Pure signal-processing utility with no RDF / ontology / Qt coupling.
Validates the Tukey (tapered cosine) window generator that the SHPB
pipeline applies before FFT, spectrogram, and ML feature extraction.

Validates that:
- Construction enforces ``alpha ∈ [0, 1]`` (raises ValueError otherwise).
- ``alpha = 0`` short-circuits to a rectangular window (``np.ones``).
- ``alpha = 1`` short-circuits to a Hann window (``np.hanning``).
- Intermediate ``alpha`` produces a flat plateau bracketed by cosine
  tapers whose lengths are ``floor(alpha * N / 2)`` on each side.
- ``generate`` rejects non-positive length with ValueError.
- ``apply`` multiplies the signal by a same-length window.
- ``compare_alphas`` returns one window per alpha, defaulting to
  ``[0.0, 0.25, 0.5, 0.75, 1.0]`` of the requested length.
- ``__repr__`` round-trips the configured alpha.
"""

import numpy as np
import pytest

from dynamat.mechanical.shpb.core import TukeyWindow


# ============================================================================
# Construction
# ============================================================================

class TestConstruction:
    """Alpha-range validation and default behavior."""

    def test_default_alpha_is_half(self):
        assert TukeyWindow().alpha == 0.5

    def test_alpha_zero_is_valid(self):
        assert TukeyWindow(alpha=0.0).alpha == 0.0

    def test_alpha_one_is_valid(self):
        assert TukeyWindow(alpha=1.0).alpha == 1.0

    def test_alpha_intermediate_is_valid(self):
        assert TukeyWindow(alpha=0.3).alpha == pytest.approx(0.3, rel=1e-12)

    def test_alpha_below_zero_raises_value_error(self):
        with pytest.raises(ValueError):
            TukeyWindow(alpha=-0.01)

    def test_alpha_above_one_raises_value_error(self):
        with pytest.raises(ValueError):
            TukeyWindow(alpha=1.01)

    def test_repr_contains_alpha(self):
        assert repr(TukeyWindow(alpha=0.25)) == "TukeyWindow(alpha=0.25)"


# ============================================================================
# generate()
# ============================================================================

class TestGenerate:
    """Window weight generation across alpha regimes."""

    def test_returns_array_of_requested_length(self):
        w = TukeyWindow(alpha=0.5).generate(length=1000)
        assert w.shape == (1000,)

    def test_alpha_zero_returns_ones(self):
        w = TukeyWindow(alpha=0.0).generate(length=256)
        np.testing.assert_array_equal(w, np.ones(256))

    def test_alpha_one_returns_hanning(self):
        w = TukeyWindow(alpha=1.0).generate(length=256)
        np.testing.assert_array_equal(w, np.hanning(256))

    def test_intermediate_alpha_has_flat_plateau(self):
        # alpha=0.5, N=1000 → taper_samples = floor(0.5*1000/2) = 250.
        # Plateau is indices [250, 750); every value there must be 1.0.
        w = TukeyWindow(alpha=0.5).generate(length=1000)
        plateau = w[250:750]
        np.testing.assert_array_equal(plateau, np.ones(plateau.size))

    def test_intermediate_alpha_taper_endpoints(self):
        # Left edge sample lies at the start of the cosine taper → 0.
        # Right edge sample is near (but not exactly) 0 because the
        # closed-form formula is not perfectly symmetric for finite N.
        w = TukeyWindow(alpha=0.5).generate(length=1000)
        assert w[0] == pytest.approx(0.0, abs=1e-12)
        assert w[999] == pytest.approx(0.0, abs=1e-3)

    def test_window_values_in_unit_interval(self):
        for alpha in (0.1, 0.25, 0.5, 0.75, 0.9):
            w = TukeyWindow(alpha=alpha).generate(length=1024)
            assert w.min() >= 0.0
            assert w.max() <= 1.0

    def test_taper_rises_monotonically_then_falls(self):
        # alpha=0.5, N=1000: left taper [0, 250), right taper [750, 1000).
        w = TukeyWindow(alpha=0.5).generate(length=1000)
        left_taper = w[:250]
        right_taper = w[750:]
        assert np.all(np.diff(left_taper) >= 0)
        assert np.all(np.diff(right_taper) <= 0)

    def test_length_zero_raises_value_error(self):
        with pytest.raises(ValueError):
            TukeyWindow(alpha=0.5).generate(length=0)

    def test_length_negative_raises_value_error(self):
        with pytest.raises(ValueError):
            TukeyWindow(alpha=0.5).generate(length=-10)

    def test_length_one_returns_single_sample(self):
        # taper_samples = floor(alpha * 1 / 2) = 0, so the formula path
        # leaves w = [1.0] unchanged.
        w = TukeyWindow(alpha=0.5).generate(length=1)
        np.testing.assert_array_equal(w, np.array([1.0]))


# ============================================================================
# apply()
# ============================================================================

class TestApply:
    """Element-wise application to a signal."""

    def test_output_length_matches_input(self):
        signal = np.linspace(0.0, 1.0, 500)
        out = TukeyWindow(alpha=0.5).apply(signal)
        assert out.shape == signal.shape

    def test_alpha_zero_returns_signal_unchanged(self):
        signal = np.linspace(-1.0, 1.0, 300)
        out = TukeyWindow(alpha=0.0).apply(signal)
        np.testing.assert_array_equal(out, signal)

    def test_multiplies_elementwise(self):
        signal = np.ones(1000)
        tukey = TukeyWindow(alpha=0.5)
        out = tukey.apply(signal)
        expected = tukey.generate(length=1000)
        np.testing.assert_array_equal(out, expected)

    def test_empty_signal_raises_value_error(self):
        with pytest.raises(ValueError):
            TukeyWindow(alpha=0.5).apply(np.array([]))


# ============================================================================
# compare_alphas()
# ============================================================================

class TestCompareAlphas:
    """Multi-alpha window generation for visual / experimental comparison."""

    def test_default_alphas(self):
        out = TukeyWindow.compare_alphas(length=128)
        assert set(out.keys()) == {0.0, 0.25, 0.5, 0.75, 1.0}

    def test_custom_alphas_list(self):
        out = TukeyWindow.compare_alphas(length=64, alphas=[0.1, 0.4])
        assert set(out.keys()) == {0.1, 0.4}

    def test_each_window_has_requested_length(self):
        out = TukeyWindow.compare_alphas(length=512)
        for w in out.values():
            assert w.shape == (512,)

    def test_alpha_zero_entry_is_ones(self):
        out = TukeyWindow.compare_alphas(length=256)
        np.testing.assert_array_equal(out[0.0], np.ones(256))

    def test_alpha_one_entry_is_hanning(self):
        out = TukeyWindow.compare_alphas(length=256)
        np.testing.assert_array_equal(out[1.0], np.hanning(256))

    def test_empty_alpha_list_returns_empty_dict(self):
        out = TukeyWindow.compare_alphas(length=128, alphas=[])
        assert out == {}
