"""Pulse detection and segmentation for SHPB signals.

Role
----
Locates and extracts stress pulses from noisy Hopkinson-bar gauge
traces using matched-filter (cross-correlation) techniques against a
unit-energy half-sine template.  Provides the upstream entry-point
of the SHPB analysis pipeline: raw oscilloscope data in, a fixed-
length centred pulse segment out (plus a separate rise-time
diagnostic).

The detector tries multiple noise-threshold multipliers per call
(``k_trials``) and, within each candidate set, scores windows by
median or peak amplitude inside an optional caller-supplied bounds
range — degrading to "best of any candidate" when the bounds
exclude every match.

Pure signal-processing — no RDF / ontology coupling, no Qt, no I/O.
The detector is pure-functional once constructed (the half-sine
template is built once in ``__init__`` and reused across calls).

Ontology Terms
--------------
None — pure signal-processing utility.  Detection parameters
(``pulse_points``, ``k_trials``, ``polarity``, etc.) are stored on
the ``dyn:PulseDetectionParams`` instance by the wizard's pulse-
detection page; this module never reads or writes them itself.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.core.tukey_window` — typically
  applied to detector output before frequency-domain processing.
- :mod:`dynamat.mechanical.shpb.core.pulse_alignment` — consumes
  segmented pulses for shift-optimisation alignment.
- :mod:`dynamat.mechanical.shpb.core.stress_strain` — final
  consumer of aligned pulses.
- :mod:`dynamat.gui.widgets.analysis.shpb.pages.pulse_detection_page`
  — wizard page that constructs and drives :class:`PulseDetector`.

References
----------
Gray, G. T. (2000). Classic Split-Hopkinson Pressure Bar Testing.
ASM Handbook, Vol. 8: Mechanical Testing and Evaluation.

Follansbee, P. S., & Frantz, C. (1983). Wave propagation in the
split Hopkinson pressure bar. Journal of Engineering Materials
and Technology, 105(1), 61-66.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence, Literal

import numpy as np
from scipy.signal import fftconvolve

logger = logging.getLogger(__name__)


# Default fraction of `pulse_points` used as the minimum distance between
# detected peaks when the caller does not pass `min_separation`.  Pulses
# closer than this are coalesced into one window.
_DEFAULT_MIN_SEPARATION_FRAC: float = 0.8

# Fraction of the cross-correlation tail used as the noise-floor estimate
# inside `_matched_filter`.  10% of the trace is enough to characterise
# the noise std for the threshold = k_sigma * std calculation.
_NOISE_ESTIMATION_FRAC: float = 0.1

# Default opposite-sign tolerance for `segment_and_center`'s polarity mask,
# as a fraction of peak magnitude.  0.0 is a hard sign floor (every
# opposite-sign sample zeroed) and is the historical behaviour; 1.0 lets
# the amplitude gate act alone.
_DEFAULT_SIGN_TOLERANCE: float = 0.0

# Half-sine template shape — the template runs from -pi*0.2 to pi*0.8 so
# the template's energy peak sits at sample (n_points/2 + n_points*0.1),
# matching the typical leading-edge offset of an SHPB pulse.
_TEMPLATE_PRE_FRAC: float = 0.2
_TEMPLATE_POST_FRAC: float = 0.8


@dataclass(frozen=True)
class Segment:
    """A centred pulse segment and where it sits in the raw trace.

    Returned by :meth:`PulseDetector.segment`; ``data`` is what
    :meth:`PulseDetector.segment_and_center` returns.

    Attributes
    ----------
    data : np.ndarray
        The centred, noise-masked segment (length ``n_points``).
    raw_start : int
        Raw-trace index of ``data[0]``: ``data[i]`` is
        ``signal[raw_start + i]`` where that index lies in the widened
        window (``context_start`` to ``context_start + n_points``) and
        zero elsewhere (the padding the centring move leaves).  Maps a
        segment index back to the raw trace, e.g. to compare arrival
        times against the bar geometry.
    centering_shift : int
        Samples the energy-centroid centring moved the window: positive
        moves the content right (the window starts earlier in the raw
        trace).  ``raw_start = context_start - centering_shift``.
    context_start : int
        Raw index where the widened window started before centring.
    """

    data: np.ndarray
    raw_start: int
    centering_shift: int
    context_start: int


def _extract(signal: np.ndarray, start: int, n_points: int) -> np.ndarray:
    """``signal[start:start + n_points]``, zero-padded where it leaves the trace."""
    out = np.zeros(n_points, dtype=float)
    lo = max(start, 0)
    hi = min(start + n_points, len(signal))
    if hi > lo:
        out[lo - start:hi - start] = signal[lo:hi]
    return out


def _shift_zero_fill(x: np.ndarray, shift: int) -> np.ndarray:
    """*x* moved right by *shift* samples (left when negative), zero-filled, same length."""
    n = len(x)
    out = np.zeros_like(x)
    if abs(shift) >= n:
        return out
    if shift >= 0:
        out[shift:] = x[:n - shift]
    else:
        out[:n + shift] = x[-shift:]
    return out


class PulseDetector:
    """Detect and segment stress pulses in SHPB gauge signals.

    Uses a matched-filter (cross-correlation) approach with a unit-
    energy half-sine template to locate pulse windows, then centres
    and noise-cleans the extracted segments.  Configuration is
    immutable post-construction; the half-sine template is built
    once in ``__init__`` and reused across every call.

    Parameters
    ----------
    pulse_points : int
        Nominal pulse duration in samples (Np).  Sets both the
        template length and the segmented-window width.
    k_trials : Sequence[float], optional
        Detection thresholds to try (sigma multipliers against the
        first-10% noise estimate).  Higher values first is
        recommended — :meth:`find_window` aggregates candidates
        across all trials.  Defaults to ``(6.0, 4.0, 2.0)``.
    polarity : {'compressive', 'tensile'}, default 'compressive'
        Sign convention for the pulse front.  Controls both the
        template polarity and the noise-suppression sign mask in
        :meth:`segment_and_center`.
    min_separation : int, optional
        Minimum allowed distance between detected peaks in samples.
        Defaults to ``int(0.8 * pulse_points)``.

    Attributes
    ----------
    pulse_points : int
        As above.
    k_trials : Sequence[float]
        As above.
    polarity : {'compressive', 'tensile'}
        As above.
    min_separation : int
        Resolved value (defaults applied).

    See Also
    --------
    dynamat.mechanical.shpb.core.tukey_window.TukeyWindow :
        Common downstream taper applied to the segmented pulse.
    dynamat.mechanical.shpb.core.pulse_alignment.PulseAligner :
        Consumes detector output for equilibrium-driven alignment.

    Examples
    --------
    >>> detector = PulseDetector(
    ...     pulse_points=15000,
    ...     k_trials=(5000, 2000, 1000),
    ...     polarity="compressive"
    ... )
    >>> window = detector.find_window(signal, lower_bound=10000)
    >>> segment = detector.segment_and_center(signal, window, n_points=25000)
    """

    def __init__(
        self,
        pulse_points: int,
        k_trials: Sequence[float] = (6.0, 4.0, 2.0),
        polarity: Literal["compressive", "tensile"] = "compressive",
        min_separation: int | None = None
    ):
        self.pulse_points = pulse_points
        self.k_trials = k_trials
        self.polarity = polarity
        self.min_separation = min_separation or int(
            _DEFAULT_MIN_SEPARATION_FRAC * pulse_points
        )

        # Build template once
        self._template = self._build_half_sine_template(pulse_points, polarity)

    @staticmethod
    def _build_half_sine_template(
        n_points: int,
        polarity: Literal["compressive", "tensile"]
    ) -> np.ndarray:
        """Build a unit-energy half-sine template.

        Parameters
        ----------
        n_points : int
            Template length in samples.
        polarity : {'compressive', 'tensile'}
            Sign convention (compressive = negative front).

        Returns
        -------
        np.ndarray
            Unit L2-norm half-sine template.
        """
        t = np.linspace(
            -np.pi * _TEMPLATE_PRE_FRAC,
            np.pi * _TEMPLATE_POST_FRAC,
            n_points,
            endpoint=False,
        )
        h = np.sin(t)
        if polarity == "compressive":
            h = -h
        return h / np.linalg.norm(h)  # unit energy

    def _matched_filter(
        self,
        signal: np.ndarray,
        k_sigma: float,
        debug: bool = False,
    ) -> list[tuple[int, int]]:
        """Run matched-filter detector for a single k_sigma threshold.

        Parameters
        ----------
        signal : np.ndarray
            Raw gauge trace (1D).
        k_sigma : float
            Detection threshold (multiples of noise std).
        debug : bool
            Print diagnostics.

        Returns
        -------
        list of tuple of (int, int)
            Detected pulse windows as (start_idx, end_idx).
        """
        # Correlate with template
        corr = fftconvolve(signal, self._template[::-1], mode="same")

        # Noise estimate from the first _NOISE_ESTIMATION_FRAC of the trace
        noise_window = max(1, int(len(corr) * _NOISE_ESTIMATION_FRAC))
        sigma = np.std(corr[:noise_window])
        thr = k_sigma * sigma
        peaks = np.where(corr > thr)[0]

        if debug:
            logger.debug(f"Matched filter: sigma={sigma:.2e}, threshold={thr:.2e}, peaks={len(peaks)}")

        if peaks.size == 0:
            return []

        # Thin the threshold crossings (every sample above thr, not correlation
        # maxima): the first, then each one min_separation past the last kept
        peaks = np.sort(peaks)
        selected = [peaks[0]]
        for p in peaks[1:]:
            if p - selected[-1] >= self.min_separation:
                selected.append(p)

        # Convert peaks to windows
        windows = []
        for pk in selected:
            start = max(0, int(pk - self.pulse_points // 2))
            end = min(len(signal), int(pk + self.pulse_points // 2))
            windows.append((start, end))
            if debug:
                logger.debug(f"  Window: peak={pk}, idx=({start},{end}), length={end-start}")

        return windows

    def find_window(
        self,
        signal: np.ndarray,
        lower_bound: int | None = None,
        upper_bound: int | None = None,
        metric: Literal["median", "peak"] = "median",
        debug: bool = False,
    ) -> tuple[int, int]:
        """Detect the best pulse window in the signal.

        Tries all k_sigma thresholds and selects the window with highest
        amplitude (measured by metric) within the specified bounds.

        Parameters
        ----------
        signal : np.ndarray
            Full gauge trace (1D).
        lower_bound : int, optional
            Discard windows starting before this index.
        upper_bound : int, optional
            Discard windows ending after this index.
        metric : {'median', 'peak'}, default 'median'
            Amplitude measure for selection.
        debug : bool
            Print diagnostics.

        Returns
        -------
        tuple of (int, int)
            Best (start_idx, end_idx) window.

        Raises
        ------
        RuntimeError
            If no valid window is found across any ``k_trials``
            threshold (after the unbounded-fallback retry).

        Notes
        -----
        Multi-threshold strategy: every value in ``self.k_trials``
        is evaluated independently, then the union of all candidate
        windows is scored by ``metric``.  When *lower_bound* /
        *upper_bound* exclude every candidate, the bounds are
        relaxed once and a warning is logged before raising.

        The window locates the pulse and need not hold all of it:
        candidates sit on threshold crossings spaced
        ``min_separation`` apart, not on correlation maxima, and are
        ``pulse_points`` long, shorter than a real pulse.
        :meth:`segment` widens the window and centres it on the
        energy centroid, which recovers the whole pulse.
        """
        windows_by_k: dict[float, list[tuple[int, int]]] = {}

        # Run detector for all k_sigma values
        for k in self.k_trials:
            if debug:
                logger.debug(f"find_window: trying k_sigma={k}")
            win_list = self._matched_filter(signal, k, debug=debug)
            windows_by_k[k] = win_list
            if debug:
                logger.debug(f"  Found {len(win_list)} window(s)")

        # Select best window across all thresholds
        best_win = None
        best_val = -np.inf

        for wlist in windows_by_k.values():
            for s, e in wlist:
                # Apply bounds filter
                if lower_bound is not None and s < lower_bound:
                    continue
                if upper_bound is not None and e > upper_bound:
                    continue

                # Measure amplitude
                seg = signal[s:e]
                val = (
                    np.max(np.abs(seg)) if metric == "peak"
                    else np.median(np.abs(seg))
                )

                if val > best_val:
                    best_val = val
                    best_win = (s, e)

        # Fallback: if bounds filtered out all candidates, retry without bounds
        if best_win is None and (lower_bound is not None or upper_bound is not None):
            all_windows = [w for wlist in windows_by_k.values() for w in wlist]
            if all_windows:
                logger.warning(
                    f"No window within bounds (lower={lower_bound}, "
                    f"upper={upper_bound}), but {len(all_windows)} "
                    f"candidate(s) exist — retrying without bounds"
                )
                for s, e in all_windows:
                    seg = signal[s:e]
                    val = (
                        np.max(np.abs(seg)) if metric == "peak"
                        else np.median(np.abs(seg))
                    )
                    if val > best_val:
                        best_val = val
                        best_win = (s, e)

        if best_win is None:
            logger.error(
                f"No pulse window found "
                f"(lower={lower_bound}, upper={upper_bound})"
            )
            raise RuntimeError("No pulse window found within bounds")

        if debug:
            bounds_str = (
                f" (bounds [{lower_bound},{upper_bound}])"
                if lower_bound is not None else ""
            )
            logger.debug(
                f"Selected window: idx={best_win}, "
                f"{metric}={best_val:.4e}{bounds_str}"
            )

        return best_win

    def segment_and_center(
        self,
        signal: np.ndarray,
        window: tuple[int, int],
        n_points: int,
        polarity: Literal["compressive", "tensile"] | None = None,
        thresh_ratio: float = 0.01,
        sign_tolerance: float = _DEFAULT_SIGN_TOLERANCE,
        debug: bool = False,
    ) -> np.ndarray:
        """Expand window, center on energy centroid, and clean noise.

        The segment array of :meth:`segment`; see there for the
        parameters and the procedure.

        Returns
        -------
        np.ndarray
            Length n_points pulse segment, centred and cleaned.
        """
        return self.segment(
            signal, window, n_points, polarity=polarity,
            thresh_ratio=thresh_ratio, sign_tolerance=sign_tolerance, debug=debug,
        ).data

    def segment(
        self,
        signal: np.ndarray,
        window: tuple[int, int],
        n_points: int,
        polarity: Literal["compressive", "tensile"] | None = None,
        thresh_ratio: float = 0.01,
        sign_tolerance: float = _DEFAULT_SIGN_TOLERANCE,
        debug: bool = False,
    ) -> Segment:
        """Expand window, center on energy centroid, and clean noise.

        Takes a detected pulse window and:
        1. Expands to n_points with padding
        2. Centers on the energy centroid (``sum(i * V**2) / sum(V**2)``)
        3. Suppresses low-amplitude and opposite-sign noise

        Parameters
        ----------
        signal : np.ndarray
            Full raw trace.
        window : tuple of (int, int)
            (start_idx, end_idx) from pulse detector.
        n_points : int
            Desired output length.
        polarity : {'compressive', 'tensile'}, optional
            Override class polarity for this segment.
        thresh_ratio : float, default 0.01
            Zero samples with |ε| < thresh_ratio * max(|ε|).
        sign_tolerance : float, default 0.0
            Fraction of peak magnitude by which opposite-sign samples
            are allowed to survive the polarity mask.  ``0.0``
            reproduces the strict behaviour (every opposite-sign
            sample zeroed); ``1.0`` disables the sign mask entirely,
            leaving only the ``thresh_ratio`` amplitude gate.
        debug : bool
            Print shift information.

        Returns
        -------
        Segment
            The segment (``.data``, length n_points, centred and
            cleaned) with its raw-trace offset and centring shift.

        Notes
        -----
        Three-step procedure: (1) widen the window with
        ``half_pad = (n_points - L) // 2`` samples of leading
        context; (2) move the window so the energy centroid
        (``sum(i * V**2) / sum(V**2)``, rounded to a sample) sits at
        the segment midpoint; (3) zero out samples whose magnitude
        falls below ``thresh_ratio * max(|seg|)`` and whose sign
        disagrees with ``polarity``.  The polarity sign mask is
        the noise-cleaning step — without it, opposite-sign noise
        survives the amplitude threshold.

        **Step (2) shifts with zero padding; it does not roll.**  The
        widened window moves by ``centering_shift`` samples; the samples
        moved past one end are dropped and the other end is zero-filled
        (``raw_start = context_start - centering_shift`` maps what is
        left back to the trace).  Until 2026-10-13 it was ``np.roll``,
        which carried the dropped samples round to the other end: on
        the 2026-10-13 corpus that wrapped more than 1 % of a pulse's
        energy onto the far end on 34 pulses (16 % on AL6061T6-0016's
        reflected pulse), and a wrapped burst survives the masks.
        Zero-filling rather than re-reading the trace beyond the window
        keeps the next wave on the bar (the transmitted bar's far-end
        reflection, at up to ~30 % of peak on that corpus) out of the
        segment and out of every integral over it.  Elsewhere the two
        agree sample for sample.

        ``sign_tolerance`` softens step (3) from a hard sign floor
        into a one-sided bound: an opposite-sign sample survives when
        its magnitude stays below ``sign_tolerance * max(|seg|)``.
        This keeps small opposite-sign excursions near the pulse toe
        and baseline (which the strict mask clips to exactly zero,
        biasing any downstream integration) while still rejecting
        large opposite-sign excursions such as a neighbouring pulse
        bleeding into the window.  The default ``0.0`` is
        behaviour-preserving.
        """
        if polarity is None:
            polarity = self.polarity

        signal = np.asarray(signal, dtype=float)
        i0, i1 = window
        L = i1 - i0
        half_pad = max(0, (n_points - L) // 2)

        # 1. Enlarge window with context (zero-padded past the trace end)
        context_start = max(0, i0 - half_pad)
        context = _extract(signal, context_start, n_points)

        # 2. Center on energy centroid: shift the window, zero-filling (no wrap)
        idx = np.arange(n_points)
        energy = context ** 2
        total = np.sum(energy)
        c = int(np.round(np.sum(idx * energy) / total)) if total > 0 else n_points // 2
        shift = (n_points // 2) - c
        raw_start = context_start - shift
        seg = _shift_zero_fill(context, shift)

        if debug:
            logger.debug(f"segment: energy centering shift={shift:+d} points (raw start {raw_start})")

        # 3. Noise suppression
        mag_max = np.max(np.abs(seg))

        # Amplitude mask
        mask = np.abs(seg) >= thresh_ratio * mag_max

        # Sign mask.  `sign_limit` is how far the signal may stray into
        # the opposite sign before it is treated as noise; at the
        # default tolerance of 0.0 this collapses to a hard sign floor.
        sign_limit = max(0.0, sign_tolerance) * mag_max
        mask &= (
            seg <= sign_limit if polarity == "compressive"
            else seg >= -sign_limit
        )

        return Segment(
            data=seg * mask,
            raw_start=int(raw_start),
            centering_shift=int(shift),
            context_start=int(context_start),
        )

    def calculate_rise_time(
        self,
        pulse: np.ndarray,
        time: np.ndarray,
        low_pct: float = 0.10,
        high_pct: float = 0.85
    ) -> float:
        """Calculate pulse rise time between percentage thresholds.

        Measures the time interval between the pulse crossing the low and high
        percentage thresholds of its peak value.

        Parameters
        ----------
        pulse : np.ndarray
            Pulse signal (1D).
        time : np.ndarray
            Time array corresponding to pulse (same length).
        low_pct : float, default 0.10
            Lower threshold as fraction of peak (e.g., 0.10 for 10%).
        high_pct : float, default 0.85
            Upper threshold as fraction of peak (e.g., 0.85 for 85%).

        Returns
        -------
        float
            Rise time in same units as time array.

        Raises
        ------
        ValueError
            If pulse doesn't cross both thresholds.

        Notes
        -----
        Polarity is auto-detected from the larger of ``|min(pulse)|``
        vs ``max(pulse)`` — the signal is treated as compressive
        when the negative excursion dominates.  No assumption is
        made about ``self.polarity`` here, so the method works
        symmetrically on incident / transmitted / reflected pulses.
        Returns the time delta between the *first* threshold
        crossings (low → high).  A degenerate pulse where the high
        threshold is crossed before the low threshold (extremely
        steep front near sampling resolution) yields a non-positive
        value — callers that need to flag this should compare
        against ``sampling_interval``.

        Examples
        --------
        >>> detector = PulseDetector(pulse_points=15000)
        >>> rise_time = detector.calculate_rise_time(pulse, time)
        """
        # Normalize to max absolute peak (positive or negative)
        peak_val = (
            np.min(pulse) if np.abs(np.min(pulse)) > np.max(pulse)
            else np.max(pulse)
        )

        val_low = low_pct * peak_val
        val_high = high_pct * peak_val

        if peak_val < 0:
            # For negative pulses (compressive)
            idx_low_arr = np.where(pulse <= val_low)[0]
            idx_high_arr = np.where(pulse <= val_high)[0]
        else:
            # For positive pulses (tensile)
            idx_low_arr = np.where(pulse >= val_low)[0]
            idx_high_arr = np.where(pulse >= val_high)[0]

        if len(idx_low_arr) == 0 or len(idx_high_arr) == 0:
            msg = f"Pulse does not cross {low_pct*100:.0f}% and {high_pct*100:.0f}% thresholds"
            logger.error(msg)
            raise ValueError(msg)

        idx_low = idx_low_arr[0]
        idx_high = idx_high_arr[0]

        rise_time = time[idx_high] - time[idx_low]

        return rise_time
