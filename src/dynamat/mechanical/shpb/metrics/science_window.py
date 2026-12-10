"""Science-window computation: 15 %–85 % of pulse duration.

Role
----
The Stage 4 metrics (FBC plateau, SRCV, RPFI, CCC, NRMSE, ISC, plus the
derived-series concordance metrics) are evaluated only inside a
"science window" — a time-aligned slice of the pulse where the bar is
neither still ramping up nor unloading.  The first 15 % of pulse
duration is the loading ramp (non-equilibrium); the last 15 % is rapid
unloading driven by wave mechanics rather than material behaviour.
This module produces the :class:`~dataclasses.ScienceWindow` descriptor
consumed by every Stage 4 evaluator (and by ``WHR_SNR`` in Stage 6).

Ontology Terms
--------------
None directly read or written.  The window indices flow into
:class:`MetricsResult.science_window` and are serialised at DQV-write
time as ``dyn:hasScienceWindowStart`` / ``dyn:hasScienceWindowEnd``
scalar literals on the trust card individual.

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.metrics.evaluator` — calls
  :func:`compute_science_window` once between Stage 3 and Stage 4.
- :mod:`dynamat.mechanical.shpb.metrics.stage_4_science` — every
  evaluator there slices its inputs by ``science_window.start_idx`` /
  ``end_idx``.
- :mod:`dynamat.mechanical.shpb.metrics.stage_6_sanity` — ``WHR_SNR``
  also operates in the science window.

Public API
----------
- :func:`compute_science_window`

Notes
-----
The window is defined by **time fractions** of the detected pulse
duration, not by stress-amplitude thresholds.  Using fixed fractions
(0.15 → 0.85 by default) keeps the metric definitions independent of
the specimen's strength regime; an amplitude-based window would shrink
or grow with material yield, biasing inter-test comparisons.

The operator's end of the response (``dyn:hasResponseEndIndex``, since
2026-12-10) caps the window's end (``end_cap``) without moving its
fractions: the window is still 15-85 % of the whole pulse, cut where the
response ends when that comes first.
"""

import numpy as np

from .dataclasses import ScienceWindow


def compute_science_window(
    stress: np.ndarray,
    pulse_start_idx: int,
    pulse_end_idx: int,
    low_fraction: float = 0.15,
    high_fraction: float = 0.85,
    end_cap: int | None = None,
) -> ScienceWindow | None:
    """Compute the 15 %–85 % pulse-duration science window.

    The returned indices are absolute positions into ``stress`` (and into
    the time-aligned strain / strain-rate / pulse arrays that share the
    same length).  Fractions are stored on the result so consumers can
    introspect the window without re-reading defaults.

    Parameters
    ----------
    stress : np.ndarray
        Stress array (1-wave or 3-wave); only used as a length /
        validity check — the values are ignored.
    pulse_start_idx : int
        Start index of the detected pulse window (from
        :class:`~core.pulse_windows.PulseDetector`).
    pulse_end_idx : int
        End index (exclusive) of the detected pulse window.
    low_fraction : float, optional
        Window start as a fraction of pulse duration (default 0.15).
    high_fraction : float, optional
        Window end as a fraction of pulse duration (default 0.85).
    end_cap : int or None, optional
        The operator's end of the response (exclusive index): the window
        ends there when it would end later; the fractions stay those of
        the whole pulse.  ``None``: no cap.

    Returns
    -------
    ScienceWindow or None
        ``None`` when the input is empty, the pulse duration is below
        the 10-sample floor, or the resulting window is degenerate
        (``end <= start``, e.g. a response that ends before the window
        starts).
    """
    if stress is None or len(stress) == 0:
        return None

    # Work within pulse boundaries
    end_idx = min(pulse_end_idx, len(stress))
    start_idx = max(pulse_start_idx, 0)
    duration = end_idx - start_idx

    if duration < 10:
        return None

    win_start = start_idx + int(low_fraction * duration)
    win_end = start_idx + int(high_fraction * duration)
    if end_cap is not None:
        win_end = min(win_end, int(end_cap))

    if win_end <= win_start:
        return None

    return ScienceWindow(
        start_idx=win_start,
        end_idx=win_end,
        low_fraction=low_fraction,
        high_fraction=high_fraction,
    )
