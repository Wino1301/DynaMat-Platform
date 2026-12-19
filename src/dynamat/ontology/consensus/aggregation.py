"""
Median aggregation for consensus values.

The consensus value is the median of the contributing tests; its
uncertainty is their scaled median absolute deviation (MAD), or the
median's standard error when the MAD is zero (ruled 2026-12-10).

- **Why the median.** A consensus gathers every test that informs it
  (on the C350 bars, 260 echo speeds; on one copper shaper, 174 rise
  times), and a few far-off tests must not move it.  The median ignores
  how far they are; the inverse-variance weighted mean it replaced
  (2026-10-28 to 2026-12-10) followed them.
- **Why the scaled MAD.** It describes how much one test scatters, as
  the standard deviation does (ruled 2026-10-28: the spread of the
  tests, not the precision of the consensus), and like the median it
  ignores outliers: ``1.4826 * median(|x - median|)`` equals the
  standard deviation for normal scatter, and up to half the tests can
  be far off without moving it.  Paired with the median, the standard
  deviation would give a value outliers cannot move but an error bar
  they can.
- **Zero MAD.** When more than half the tests hold the same value the
  MAD is zero though the others scatter; the median's standard error
  (``1.2533 * SD / sqrt(n)``, kept as :attr:`ConsensusResult.standard_error`)
  is stated instead.  It is not a floor under every MAD: it comes from
  the standard deviation, so one far-off test raises it (42 echo speeds
  4900-4940 m/s and one at 9000: standard error 122 m/s, MAD 15.6 m/s),
  and a floor would hand the error bar back to the outliers.

On the C350 echo speeds of 2026-12-10 (260 tests): median 4918.9 m/s,
scaled MAD 7.6 m/s, SD 10.0 m/s, standard error of the median 0.78 m/s.

Role
----
Pure-math helper of the consensus pipeline.  Kept free of ontology and
filesystem dependencies so the aggregation logic can be unit-tested in
isolation.  Consumed by :class:`ConsensusRunner`, which wraps these
results with TTL I/O and ``qudt:QuantityValue`` BNode construction.

Ontology Terms
--------------
None -- this module is pure numerics. Ontology coupling lives in
:mod:`dynamat.ontology.consensus.consensus_runner`.

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.consensus_runner` -- caller; wraps this
  aggregator with TTL I/O and ``qudt:QuantityValue`` BNode construction.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

#: Scales the MAD to the standard deviation of normal scatter (1 / Phi^-1(3/4)).
MAD_TO_SD = 1.4826

#: Ratio of the median's standard error to the mean's for normal scatter (sqrt(pi / 2)).
MEDIAN_SE_FACTOR = math.sqrt(math.pi / 2)


@dataclass(frozen=True)
class ConsensusResult:
    """
    Result of a median aggregation.

    Consumed only by :class:`ConsensusRunner` today, which serializes the
    result as a ``qudt:QuantityValue`` BNode with ``dc:source "Consensus"``
    and the run that computed it, informed by each contributing test.

    Attributes
    ----------
    value : float
        Median of the measurements.
    uncertainty : float
        The scaled MAD (:data:`MAD_TO_SD` times the median absolute
        deviation), or :attr:`standard_error` when the MAD is zero: the
        spread of one test, written as ``qudt:standardUncertainty``.
    standard_error : float
        Standard error of the median, ``1.2533 * SD / sqrt(n)``: the
        precision of the consensus value itself (logged, not written).
    n_tests : int
        Number of measurements aggregated.
    test_uris : list of str
        URIs of the contributing tests, in input order.
    """

    value: float
    uncertainty: float
    standard_error: float
    n_tests: int
    test_uris: list[str] = field(default_factory=list)


def median_consensus(
    measurements: Sequence[tuple[float, str]],
    min_tests: int = 3,
) -> ConsensusResult | None:
    """
    The median of *measurements*, with the scaled MAD as its uncertainty.

    Parameters
    ----------
    measurements : sequence of (value, test_uri)
        One measured value per test; non-finite values are dropped.
    min_tests : int, optional
        Fewest measurements aggregated (default 3).

    Returns
    -------
    ConsensusResult or None
        ``None`` when fewer than *min_tests* finite values remain.

    Examples
    --------
    >>> r = median_consensus([(10.0, "a"), (11.0, "b"), (12.0, "c"), (13.0, "d")])
    >>> r.value, round(r.uncertainty, 4), round(r.standard_error, 4)
    (11.5, 1.4826, 0.809)
    """
    kept = [(float(value), uri) for value, uri in measurements if math.isfinite(value)]
    if len(kept) < min_tests:
        return None
    values = [value for value, _ in kept]
    median = statistics.median(values)
    mad = MAD_TO_SD * statistics.median(abs(value - median) for value in values)
    standard_error = MEDIAN_SE_FACTOR * statistics.stdev(values) / math.sqrt(len(values))
    return ConsensusResult(
        value=median,
        uncertainty=mad if mad > 0 else standard_error,
        standard_error=standard_error,
        n_tests=len(kept),
        test_uris=[uri for _, uri in kept],
    )
