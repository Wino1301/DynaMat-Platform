"""Bounds derivation: versioned parameter-bounds cards from unbounded fits.

Role
----
Third member of the calibration umbrella (beside :mod:`..pinn` and
:mod:`..fit`): derives the :class:`dyn:JCParameterBounds` /
:class:`dyn:ZAParameterBounds` cards the other two consume, instead of
consuming one itself.  A derivation is a free Levenberg-Marquardt
reference fit over a DQV-gated dataset, a corridor proposal
(``center +/- k*sigma``), and a writer that lands the versioned card +
its :class:`dyn:BoundsDerivationActivity` under
``calibration/<material>/bounds/`` — discovered from there by
:mod:`dynamat.ontology.query.bounds_card_index`.

Public API
----------
- :class:`UnboundedFitResult`, :func:`run_unbounded_fit`,
  :func:`propose_corridors` (from :mod:`.engine`)
"""

from .engine import (  # noqa: F401
    UnboundedFitResult,
    propose_corridors,
    run_unbounded_fit,
)

__all__ = [
    "UnboundedFitResult",
    "propose_corridors",
    "run_unbounded_fit",
]
