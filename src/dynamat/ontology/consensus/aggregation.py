"""Inverse-variance weighted mean aggregation for consensus values."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class ConsensusResult:
    """Result of inverse-variance weighted aggregation.

    Attributes
    ----------
    value : float
        Weighted mean of the measurements.
    uncertainty : float
        Combined standard uncertainty (1 / sqrt(sum of weights)).
    n_tests : int
        Number of contributing measurements.
    test_uris : list of str
        URIs of the contributing test instances.
    """

    value: float
    uncertainty: float
    n_tests: int
    test_uris: List[str] = field(default_factory=list)


def inverse_variance_weighted_mean(
    measurements: List[Tuple[float, float, str]],
    min_tests: int = 3,
) -> Optional[ConsensusResult]:
    """Compute inverse-variance weighted mean from test measurements.

    Parameters
    ----------
    measurements : list of (value, uncertainty, test_uri)
        Each entry is a measured value with its standard uncertainty and
        the URI of the test that produced it.  Entries with uncertainty
        <= 0 are silently skipped.
    min_tests : int, optional
        Minimum number of valid measurements required.  Returns ``None``
        if fewer valid measurements exist.

    Returns
    -------
    ConsensusResult or None
        ``None`` if fewer than *min_tests* valid measurements.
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
