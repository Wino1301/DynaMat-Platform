"""
Inverse-variance weighted mean aggregation for consensus values.

Role
----
Pure-math helper of the consensus pipeline.  Kept free of ontology and
filesystem dependencies so the aggregation logic can be unit-tested in
isolation.  Consumed by :class:`ConsensusRunner`, which wraps these
results with TTL I/O and ``qudt:QuantityValue`` BNode construction.

Ontology Terms
--------------
None — this module is pure numerics. Ontology coupling lives in
:mod:`dynamat.ontology.consensus.consensus_runner`.

Related Modules
---------------
- :mod:`dynamat.ontology.consensus.consensus_runner` — caller; wraps this
  aggregator with TTL I/O and ``qudt:QuantityValue`` BNode construction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class ConsensusResult:
    """
    Result of an inverse-variance weighted aggregation.

    Consumed only by :class:`ConsensusRunner` today, which serializes the
    result as a ``qudt:QuantityValue`` BNode with ``dc:source "Consensus"``
    and ``prov:wasDerivedFrom`` links to each contributing test URI.

    Attributes
    ----------
    value : float
        Weighted mean of the measurements.
    uncertainty : float
        Combined standard uncertainty (``1 / sqrt(sum of weights)``).
    n_tests : int
        Number of contributing measurements.
    test_uris : list of str
        URIs of the contributing test instances.

    See Also
    --------
    inverse_variance_weighted_mean : Factory that produces this result.
    dynamat.ontology.consensus.consensus_runner.ConsensusRunner :
        Serializes a ``ConsensusResult`` into catalog TTL.
    """

    value: float
    uncertainty: float
    n_tests: int
    test_uris: List[str] = field(default_factory=list)


def inverse_variance_weighted_mean(
    measurements: List[Tuple[float, float, str]],
    min_tests: int = 3,
) -> Optional[ConsensusResult]:
    """
    Compute an inverse-variance weighted mean from test measurements.

    Inverse-variance weighting is chosen so that tests with smaller
    reported uncertainty contribute more to the consensus — higher
    confidence inputs pull the mean proportionally harder.  The
    ``min_tests`` gate prevents a consensus being published before enough
    independent measurements have been collected.

    Parameters
    ----------
    measurements : list of (value, uncertainty, test_uri)
        Each entry is a measured value with its standard uncertainty and
        the URI of the test that produced it.  Entries with uncertainty
        ``<= 0`` are silently skipped.
    min_tests : int, optional
        Minimum number of valid measurements required.  Returns ``None``
        if fewer valid measurements exist.  Defaults to ``3``.

    Returns
    -------
    ConsensusResult or None
        The weighted-mean result, or ``None`` if fewer than *min_tests*
        valid measurements remain after filtering.
    """
    valid = [(v, u, uri) for v, u, uri in measurements if u > 0]

    if len(valid) < min_tests:
        return None

    weights = [1.0 / (u ** 2) for _, u, _ in valid]
    total_weight = sum(weights)

    weighted_mean = sum(w * v for w, (v, _, _) in zip(weights, valid)) / total_weight
    combined_unc = 1.0 / math.sqrt(total_weight)

    return ConsensusResult(
        value=weighted_mean,
        uncertainty=combined_unc,
        n_tests=len(valid),
        test_uris=[uri for _, _, uri in valid],
    )
