"""Science window computation: 15%-85% of pulse duration.

The science window defines the time regime where SHPB data is most informative
for constitutive model calibration. The first 15% of pulse duration is the
loading ramp (non-equilibrium). The last 15% is rapid unloading (wave
mechanics, not material behavior).
"""

import numpy as np

from .dataclasses import ScienceWindow


def compute_science_window(
    stress: np.ndarray,
    pulse_start_idx: int,
    pulse_end_idx: int,
    low_fraction: float = 0.15,
    high_fraction: float = 0.85,
) -> ScienceWindow | None:
    """Compute the 15%-85% pulse duration science window.

    The window is defined as a fraction of the total pulse duration
    (time-based), not by stress amplitude thresholds.

    Args:
        stress: Stress array (1-wave or 3-wave).
        pulse_start_idx: Start index of detected pulse.
        pulse_end_idx: End index of detected pulse.
        low_fraction: Start of window as fraction of pulse duration (default 0.15).
        high_fraction: End of window as fraction of pulse duration (default 0.85).

    Returns:
        ScienceWindow or None if window cannot be determined.
    """
    if stress is None or len(stress) == 0:
        return None

    # Work within pulse boundaries
    end_idx = min(pulse_end_idx, len(stress))
    start_idx = max(pulse_start_idx, 0)
    duration = end_idx - start_idx

    if duration < 10:
        return None

    # Window is a fraction of pulse duration
    win_start = start_idx + int(low_fraction * duration)
    win_end = start_idx + int(high_fraction * duration)

    if win_end <= win_start:
        return None

    return ScienceWindow(
        start_idx=win_start,
        end_idx=win_end,
        low_fraction=low_fraction,
        high_fraction=high_fraction,
    )
