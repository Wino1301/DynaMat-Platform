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

Ontology Terms
--------------
- ``dyn:JCParameterBounds`` / ``dyn:ZAParameterBounds`` — the versioned
  corridor cards this package derives
- ``dyn:BoundsDerivationActivity`` — the activity recorded per derivation
- ``qudt:lowerBound`` / ``qudt:upperBound`` — the corridor endpoints
  written onto each parameter path

Related Modules
---------------
- :mod:`dynamat.ontology.query.bounds_card_index` — discovers the cards
  written here and resolves the active one
- :mod:`dynamat.models.calibration.pinn`,
  :mod:`dynamat.models.calibration.fit` — the two methods that consume
  the corridors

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
