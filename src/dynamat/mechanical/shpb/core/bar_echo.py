"""
Bar echo speed: a bar's wave speed from its free-end echo, c = 2 L / lag.

Role
----
Measures the wave speed of the **transmission bar** of an SHPB test from
one gauge trace.  The transmitted pulse passes the bar's gauge, reflects
as tension at the bar's free end, reflects again (compressive) at the
bar joint as the bars separate, and passes the gauge a second time
``2 L / c`` after the first, ``L`` being the bar's length.  The lag
between the two passes is the peak of the normalised cross-correlation
of the first pass with the trace that follows, refined to a fraction of
a sample by a parabola through the peak.

What enters it, and what does not:

- **No gauge distance.** The two passes are read at the same gauge, so
  the gauge's position cancels; the catalog's gauge distances (which
  the front-based elastic measurement needed, and some of which were
  derived from test timing) do not enter.
- **No bar joint, specimen or pulse front.** Both passes have the same
  shape, so no front fraction is chosen, and neither the joint's grease
  nor the specimen sits between them.
- **The bar length.** Its uncertainty is a systematic on every value:
  1 mm on the C350 transmission bar's 1828.8 mm moves every echo by
  2.7 m/s.

Validated 2026-12-10 on the C350 bars: 27 elastic and 233 specimen
tests, correlation 0.976 or more, 4883-4962 m/s, median 4918.9 m/s,
scaled MAD 7.6 m/s.  The **incident bar** gives no usable echo in a
specimen test (its far end meets the momentum trap, not a free end:
median correlation 0.57 over 237 tests), so only the transmission bar is
measured.

**It needs a pulse that keeps its shape.**  On the DCS bars (ST4140,
3 ft / 0.25 in) the front stretches as it travels, the more so the larger
the strain, and the passes overlap (163 us apart): the echo reads
4879-5049 m/s, falling 56-125 m/s per volt of amplitude within a striker
(122 tests, 2026-12-15).  Nothing in one trace gives such a test away:
its correlation (0.967 or more), echo amplitude, pulse length and quiet
time between passes all overlap the C350 tests'.  So the bar's catalog
entry says it (``dyn:isEchoUnusable``), and the record writer does not
call this module for it.

Pure numerical computation: no RDF, no Qt, no I/O.  SI units throughout.

Ontology Terms
--------------
- ``dyn:hasEchoSpeed`` <- :attr:`EchoSpeed.speed` and
  :attr:`EchoSpeed.uncertainty` (written by
  :func:`dynamat.mechanical.shpb.io.record_writer.add_echo_speed`, not
  this module)
- ``dyn:isEchoUnusable`` -- a bar the writer does not measure
- ``dyn:hasOriginalLength`` -- the bar length ``L`` the caller passes

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.record_writer` -- writes each test's
  value on its transmission bar.
- :mod:`dynamat.ontology.consensus` -- aggregates the values into the
  bar's echo-speed Consensus and its material's ``dyn:hasWaveSpeed``.
- :mod:`dynamat.mechanical.shpb.core.pulse_characteristics` --
  :func:`calculate_measured_wave_speed`, the front-based measurement: a
  ``dyn:isEchoUnusable`` bar's speed, and acceptance check 2 (a check on
  the joint and the gauge distances) on every elastic test.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.signal import correlate

#: Lag search band: the reference (catalog) wave speed +- this fraction.
#: The echo found on the C350 bars sits within 1 % of the catalog value;
#: the band also keeps the bar's other waves out (the tensile free-end
#: reflection correlates with the opposite sign; a second loading pulse
#: through the specimen arrives at the incident bar's round trip, ~1.3x
#: the echo's lag on the C350 bars).
ECHO_SPEED_BAND = 0.08

#: Lowest normalised correlation accepted.  Every echo measured on the
#: C350 tests reached 0.976; the incident bar's failed echoes 0.57.
MIN_ECHO_CORRELATION = 0.95

#: Margin kept around the pulse in the reference copy (s).
ECHO_PAD_S = 10e-6

#: Fraction of the window's peak that marks the pulse's extent in it.
ECHO_EXTENT_FRACTION = 0.05

#: Samples ahead of the window used for the baseline when the window
#: starts too early to have more.
_MIN_BASELINE_SAMPLES = 100


class EchoSpeed(NamedTuple):
    """
    One echo-speed measurement.

    Attributes
    ----------
    speed : float
        ``2 L / lag`` (m/s).
    uncertainty : float
        Standard uncertainty (m/s): the bar length's and one sample of
        timing, combined in quadrature.
    lag : float
        Delay between the two passes (s).
    correlation : float
        Normalised cross-correlation at the peak (1 is an exact copy).
    """

    speed: float
    uncertainty: float
    lag: float
    correlation: float


class EchoNotFound(ValueError):
    """No echo the measurement accepts: the reason is the message."""


def measure_echo_speed(
    trace: np.ndarray,
    window: tuple[int, int],
    *,
    bar_length: float,
    sampling_interval: float,
    reference_speed: float,
    bar_length_unc: float = 0.0,
) -> EchoSpeed:
    """
    The bar's wave speed from the echo of the pulse in *window*.

    Parameters
    ----------
    trace : numpy.ndarray
        The bar gauge's whole raw trace (any unit; volts as recorded).
    window : tuple of int
        ``(start, end)`` sample indices of the pulse's first pass in
        *trace* (the transmitted pulse's analysis window).
    bar_length : float
        The bar's length ``L`` (m).
    sampling_interval : float
        Sampling interval of *trace* (s).
    reference_speed : float
        Expected wave speed (m/s), the bar material's catalog value: the
        lag is searched within :data:`ECHO_SPEED_BAND` of ``2 L /
        reference_speed``.
    bar_length_unc : float, optional
        Standard uncertainty of *bar_length* (m).  Default 0.

    Returns
    -------
    EchoSpeed

    Raises
    ------
    EchoNotFound
        The window holds no pulse, the record ends before the echo, the
        correlation peaks on the band's edge (no echo inside it) or stays
        below :data:`MIN_ECHO_CORRELATION`.
    ValueError
        A non-positive length, interval or reference speed.

    Notes
    -----
    The reference copy is the window's pulse, from the first to the last
    sample above :data:`ECHO_EXTENT_FRACTION` of its peak (after the
    baseline ahead of the window is removed), with :data:`ECHO_PAD_S` on
    either side.  The correlation is computed for every lag of the band
    at once (FFT), each candidate segment centred and normalised, so
    neither the baseline nor the echo's attenuation moves the peak.
    """
    if bar_length <= 0 or sampling_interval <= 0 or reference_speed <= 0:
        raise ValueError("bar length, sampling interval and reference speed must be positive")
    x = np.asarray(trace, dtype=float)
    start, end = int(window[0]), int(window[1])
    if not 0 <= start < end <= len(x):
        raise EchoNotFound(f"window {start}-{end} is not inside the {len(x)}-sample trace")
    x = x - np.median(x[:max(start, _MIN_BASELINE_SAMPLES)])
    pulse = np.abs(x[start:end])
    above = np.flatnonzero(pulse > ECHO_EXTENT_FRACTION * pulse.max()) if pulse.max() > 0 else []
    if len(above) == 0:
        raise EchoNotFound("the window holds no pulse")
    pad = int(round(ECHO_PAD_S / sampling_interval))
    s = max(start + int(above[0]) - pad, 0)
    e = min(start + int(above[-1]) + pad, len(x))
    ref = x[s:e]
    n = len(ref)

    two_l = 2.0 * bar_length
    lo = int(math.floor(two_l / (reference_speed * (1 + ECHO_SPEED_BAND)) / sampling_interval))
    hi = int(math.ceil(two_l / (reference_speed * (1 - ECHO_SPEED_BAND)) / sampling_interval))
    hi = min(hi, len(x) - s - n)
    if hi <= lo + 2:
        raise EchoNotFound(f"the record ends {(len(x) - e) * sampling_interval * 1e6:.0f} us after the pulse, "
                           f"before its echo ({two_l / reference_speed * 1e6:.0f} us)")

    r0 = ref - ref.mean()
    r0 /= np.linalg.norm(r0)
    seg = x[s + lo:s + hi + n]
    dots = correlate(seg, r0, mode="valid", method="fft")         # lags lo..hi
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    cs2 = np.concatenate([[0.0], np.cumsum(seg * seg)])
    s1, s2 = cs[n:] - cs[:-n], cs2[n:] - cs2[:-n]
    cc = dots / np.sqrt(np.maximum(s2 - s1 * s1 / n, 1e-300))    # r0 is centred: dots ignore seg's mean
    k = int(np.argmax(cc))
    peak = float(cc[k])
    if k == 0 or k == len(cc) - 1:
        raise EchoNotFound(f"the correlation peaks on the search band's edge ({peak:.3f}): "
                           f"no echo within {ECHO_SPEED_BAND:.0%} of {reference_speed:.0f} m/s")
    if peak < MIN_ECHO_CORRELATION:
        raise EchoNotFound(f"echo correlation {peak:.3f} is below {MIN_ECHO_CORRELATION}")
    a, b, c = cc[k - 1], cc[k], cc[k + 1]
    den = a - 2 * b + c
    frac = 0.5 * (a - c) / den if den else 0.0
    lag = (lo + k + frac) * sampling_interval
    speed = two_l / lag
    uncertainty = speed * math.hypot(bar_length_unc / bar_length, sampling_interval / lag)
    return EchoSpeed(speed, uncertainty, lag, peak)
