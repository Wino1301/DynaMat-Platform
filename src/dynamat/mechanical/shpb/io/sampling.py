"""
Sampling-interval estimation from a raw SHPB time column.

Role
----
**The single estimator** for "how far apart are these samples".  Both the
wizard's raw-data page and the headless regenerator resolve their time base
through here, so the value written to ``dyn:hasSamplingInterval`` and the
value replayed from it cannot drift apart.

Why not the median
------------------
The obvious ``median(diff(t))`` is wrong on this data, and wrong by enough to
matter.  :meth:`CSVDataHandler.save_to_csv` writes ``raw/`` with
``float_format='%.6f'``, quantising the time column to 1e-06 ms.  A true
1.25e-05 ms spacing therefore lands on disk as an alternating
1.2e-05 / 1.3e-05 dither — 80002 against 80001 samples on a 160004-point
record.  With an odd number of diffs the median is a real sample rather than
their mean, so it returns whichever side happens to hold one extra point:

    median  ->  1.2e-05  or  1.3e-05     (a +/-4% error, decided by one sample)
    span    ->  1.2499997e-05            (~5e-7 relative)

Every time-integrated output scales linearly with this: strain, bar
displacement, absorbed energy, adiabatic temperature rise.  Stress and strain
*rate* do not integrate over ``dt`` and are unaffected, which is exactly why a
4% error in it went unnoticed — the headline curves look right.

This was not hypothetical.  ``median`` over the first 1000 samples was the
wizard's estimator through 2026-08, and every ``dyn:hasSamplingInterval`` in
the synced tree reproduces it bit for bit: 0.012 or 0.013 μs, never 0.0125.

Ontology Terms
--------------
- ``dyn:hasSamplingInterval`` — what the estimate is persisted as
- ``dyn:hasSeriesUnit`` — the unit the raw time column declares

Related Modules
---------------
- :mod:`dynamat.mechanical.shpb.io.csv_data_handler` — writes the ``%.6f``
  raw CSV whose quantisation this compensates for
- :mod:`dynamat.mechanical.shpb.regenerate` — replays the stored interval
- ``tools/migrations/backfill_sampling_interval.py`` — rewrites literals produced by
  the superseded median estimator
"""
from __future__ import annotations

import logging
import math

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)

# The endpoint span averages the `%.6f` dither down to roughly 5e-7 relative
# — about 6 significant figures.  Rounding there removes the quantisation
# noise without inventing precision the measurement does not support, and
# collapses a whole campaign onto one canonical value (0.0125 μs at 80 MHz)
# instead of a scatter of 8th-digit variants.
SIGNIFICANT_FIGURES = 6

# How far the precise (span) and robust (median) estimators may disagree
# before the record is judged non-uniform.  The `%.6f` dither puts them ~4%
# apart on real data, so this is deliberately loose: it is a corruption
# tripwire, not a precision check.
_UNIFORMITY_FACTOR = 2.0


def round_significant(value: float, figures: int = SIGNIFICANT_FIGURES) -> float:
    """*value* rounded to *figures* significant figures.

    Zero, NaN and infinity pass through untouched — there is no meaningful
    significant-figure rounding for them.
    """
    if not value or not math.isfinite(value):
        return value
    exponent = math.floor(math.log10(abs(value)))
    return round(value, -(exponent - figures + 1))


def measure_sampling_interval(time: npt.ArrayLike) -> float | None:
    """Sample spacing of *time*, in whatever unit *time* is expressed in.

    Estimated across the **span between the first and last finite samples**,
    divided by the number of sample *intervals* separating them, then rounded
    to :data:`SIGNIFICANT_FIGURES` — see the module docstring for why this is
    not ``median(diff(t))``.

    Note the division is by the index distance, not by the count of surviving
    samples.  Compacting the array first and dividing by ``n - 1`` would be
    wrong whenever a NaN sits in the *interior*: dropping it removes a sample
    but not the two intervals it spanned, so the estimate inflates by roughly
    one interval per hole.  Indexing sidesteps that — a hole costs precision,
    never correctness.

    Assumes a uniformly sampled record, which SHPB DAQ output is.  A record
    with a genuine gap would be better described by the median, but such a
    record also breaks the fixed-``dt`` time axis every downstream stage
    builds, so it is out of contract either way.

    Parameters
    ----------
    time : array-like
        The raw time column.  Non-finite entries are tolerated anywhere.

    Returns
    -------
    float or None
        ``None`` when fewer than two finite samples are present, or when the
        resulting spacing is not finite and positive.
    """
    arr = np.asarray(time, dtype=float)
    finite = np.flatnonzero(np.isfinite(arr))
    if finite.size < 2:
        return None
    first, last = int(finite[0]), int(finite[-1])
    step = float((arr[last] - arr[first]) / (last - first))
    if not math.isfinite(step) or step <= 0:
        return None

    # Cross-check the span against the median.  The span is the precise
    # estimator but it reads only two samples, so a corrupt or truncated tail
    # moves it without trace; the median is the imprecise estimator but it is
    # robust, which is exactly the complementary property.  On a real record
    # the two agree to within the quantisation dither (~4%); an order of
    # magnitude apart means the record is not uniformly sampled, and no
    # single `dt` describes it.  Refuse rather than return a plausible wrong
    # number — every caller can fall back, none can detect this.
    # Per-*interval* spacing, so a hole contributes its own width rather than
    # a multiple of it.  Comparing raw `diff(values)` would count a two-wide
    # gap as a double-length step and read a perfectly uniform record with a
    # few dropouts as non-uniform.
    median = float(np.median(
        np.diff(arr[finite]) / np.diff(finite).astype(float)
    ))
    if not math.isfinite(median) or median <= 0 or not (
        1.0 / _UNIFORMITY_FACTOR <= step / median <= _UNIFORMITY_FACTOR
    ):
        logger.warning(
            "Raw time column is not uniformly sampled: endpoint span gives "
            "%.6g but the median spacing is %.6g — refusing to guess a "
            "sampling interval", step, median,
        )
        return None
    return round_significant(step)
