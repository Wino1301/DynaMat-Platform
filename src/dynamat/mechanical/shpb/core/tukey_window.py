"""Tukey window generation for SHPB signal processing.

Role
----
Generates Tukey (tapered cosine) window weights used by the SHPB
pipeline before frequency-domain operations (FFT, spectrogram) and
machine-learning feature extraction.  Tapering reduces edge effects
and Gibbs phenomena that arise when finite signals are treated as
periodic.  The window is parameterised by a single taper fraction
``alpha ∈ [0, 1]`` — α=0 collapses to a rectangular window, α=1 to a
Hann window, and intermediate values blend a flat plateau with
cosine-tapered shoulders.

Pure signal-processing utility — no RDF / ontology coupling, no Qt,
no I/O.  Stateless beyond the configured ``alpha`` value.

Ontology Terms
--------------
None — pure signal-processing utility, no RDF terms referenced.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.pulse_windows` — provides the
  :class:`PulseDetector` whose segments this window typically tapers.
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — consumes
  tapered pulses for equilibrium-driven shift optimisation.

References
----------
Harris, F. J. (1978). On the use of windows for harmonic analysis with the
discrete Fourier transform. Proceedings of the IEEE, 66(1), 51-83.
"""
from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger(__name__)


class TukeyWindow:
    """Generate Tukey (tapered cosine) windows for signal processing.

    The Tukey window is a rectangular window with cosine-tapered
    edges, useful for reducing edge effects in frequency-domain
    operations and preparing signals for machine-learning analysis.
    It is parameterised by ``α ∈ [0, 1]``:

    - α = 0: Rectangular window (no taper)
    - α = 1: Hann window (full taper)
    - α = 0.5: Half tapered, half flat (common for SHPB)

    Parameters
    ----------
    alpha : float, default 0.5
        Taper fraction.  Must be in ``[0, 1]``.

        - 0.0 = rectangular window (no tapering)
        - 0.5 = half-tapered (recommended for SHPB)
        - 1.0 = Hann window (full tapering)

    Attributes
    ----------
    alpha : float
        The configured taper fraction.

    Raises
    ------
    ValueError
        If ``alpha`` is outside ``[0, 1]`` at construction.

    See Also
    --------
    numpy.hanning : Hann window — equivalent to ``TukeyWindow(alpha=1.0)``.
    TukeyWindow.compare_alphas : Generate multiple windows for visual comparison.

    Examples
    --------
    >>> window_gen = TukeyWindow(alpha=0.5)
    >>> weights = window_gen.generate(length=10000)
    >>> tapered_signal = signal * weights

    >>> # One-shot apply()
    >>> tukey = TukeyWindow(alpha=0.3)
    >>> inc_tapered = tukey.apply(incident)
    >>> trs_tapered = tukey.apply(transmitted)
    """

    def __init__(self, alpha: float = 0.5):
        if not 0.0 <= alpha <= 1.0:
            msg = f"alpha must be in [0, 1], got {alpha}"
            logger.error(msg)
            raise ValueError(msg)
        self.alpha = alpha

    def generate(self, length: int) -> np.ndarray:
        """Generate Tukey window of specified length.

        Parameters
        ----------
        length : int
            Window length in samples.  Must be positive.

        Returns
        -------
        np.ndarray
            Tukey window weights in range ``[0, 1]``, shape ``(length,)``.

        Raises
        ------
        ValueError
            If ``length`` is not positive.

        Notes
        -----
        The Tukey window is defined as:

        w[n] = 0.5 * (1 + cos(π * (2n/αN - 1)))        for 0 ≤ n < αN/2
        w[n] = 1                                        for αN/2 ≤ n < N(1-α/2)
        w[n] = 0.5 * (1 + cos(π * (2n/αN - 2/α + 1)))  for N(1-α/2) ≤ n < N

        where N is the window length and α is the taper fraction.
        The α=0 and α=1 cases are short-circuited for efficiency
        (returning ``np.ones`` and ``np.hanning`` respectively).
        """
        if length <= 0:
            msg = f"length must be positive, got {length}"
            logger.error(msg)
            raise ValueError(msg)

        # Special cases for efficiency
        if self.alpha == 0.0:
            return np.ones(length)
        elif self.alpha == 1.0:
            return np.hanning(length)

        # General Tukey window
        n = np.arange(length)
        w = np.ones(length)

        # Taper length (number of samples in each taper)
        taper_samples = int(np.floor(self.alpha * length / 2.0))

        if taper_samples > 0:
            # Left taper (rising edge)
            left_idx = n < taper_samples
            w[left_idx] = 0.5 * (
                1.0 + np.cos(np.pi * (2.0 * n[left_idx] / (self.alpha * length) - 1.0))
            )

            # Right taper (falling edge)
            right_idx = n >= (length - taper_samples)
            w[right_idx] = 0.5 * (
                1.0 + np.cos(np.pi * (
                    2.0 * n[right_idx] / (self.alpha * length)
                    - 2.0 / self.alpha + 1.0
                ))
            )

        return w

    def apply(self, signal: np.ndarray) -> np.ndarray:
        """Apply Tukey window to a signal.

        Convenience wrapper that generates a window matching ``len(signal)``
        and multiplies element-wise.

        Parameters
        ----------
        signal : np.ndarray
            Input signal to taper.

        Returns
        -------
        np.ndarray
            Tapered signal, same length and dtype as input.

        Raises
        ------
        ValueError
            Propagated from :meth:`generate` if ``len(signal)`` is zero.

        See Also
        --------
        TukeyWindow.generate : Underlying weight generator.

        Examples
        --------
        >>> tukey = TukeyWindow(alpha=0.5)
        >>> tapered = tukey.apply(raw_signal)
        """
        weights = self.generate(len(signal))
        return signal * weights

    @staticmethod
    def compare_alphas(
        length: int,
        alphas: list[float] | None = None
    ) -> dict[float, np.ndarray]:
        """Generate multiple Tukey windows with different alpha values.

        Useful for visualizing the effect of different taper fractions
        or experimenting with different tapering strategies for ML input.

        Parameters
        ----------
        length : int
            Window length in samples.
        alphas : list[float], optional
            List of alpha values to generate.
            Defaults to [0.0, 0.25, 0.5, 0.75, 1.0].

        Returns
        -------
        dict[float, np.ndarray]
            Dictionary mapping alpha values to window arrays.

        Examples
        --------
        >>> windows = TukeyWindow.compare_alphas(length=1000)
        >>> import matplotlib.pyplot as plt
        >>> for alpha, window in windows.items():
        ...     plt.plot(window, label=f'α={alpha}')
        >>> plt.legend()
        >>> plt.xlabel('Sample')
        >>> plt.ylabel('Window weight')
        >>> plt.title('Tukey windows with different α values')
        >>> plt.show()
        """
        if alphas is None:
            alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

        return {
            alpha: TukeyWindow(alpha).generate(length)
            for alpha in alphas
        }

    def __repr__(self) -> str:
        return f"TukeyWindow(alpha={self.alpha})"
