"""Power-law hardening: a flow stress for a material without a card.

Role
----
Where no calibration exists, the flow stress can still be written from
three catalog values::

    sigma = sigma_y + K * eps**n

:class:`PowerLaw` is that law as a
:class:`~dynamat.models.constitutive.stress_source.StressSource`, so a
forward solver takes it in place of a calibrated card.  It is the
Johnson-Cook strain term alone (``A``, ``B``, ``n``), with no effect of
strain rate or temperature.

Ontology Terms
--------------
- ``dyn:PowerLawHardening`` — the ``dyn:ConstitutiveModel`` individual
- ``dyn:hasYieldStrength`` / ``dyn:hasHardeningConstant`` /
  ``dyn:hasHardeningExponent`` — ``sigma_y``, ``K`` and ``n`` on a
  ``dyn:Material``; read by :mod:`dynamat.mechanical.shpb.planning.catalog`

Related Modules
---------------
- :mod:`.stress_source` — the interface, and :class:`FlowLaw` for a
  calibrated model.
- :mod:`.johnson_cook` — the same strain term with rate and temperature.

Notes
-----
**Not in the registry.**  A registered
:class:`~dynamat.models.constitutive.base.ConstitutiveModel` can be
calibrated: it names its card, bounds and activity classes.  The power law
is read from the catalog and has none.

**Which strain.**  ``eps`` is the total true strain, as for the calibrated
models.  Handbook values are often fitted to the plastic part; the two
differ by the elastic strain, about 1 % strain at most.

**Which values.**  ``K`` and ``n`` belong to the ``sigma_y`` they were
fitted with.  Values for ``sigma = K * eps**n`` (Hollomon, no yield term)
are a different pair: used here they overestimate the stress by
``sigma_y``.  Quasi-static values leave out rate hardening, so the stress
at SHPB rates comes out low and the strain high.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PowerLaw:
    """``sigma = sigma_y + K * eps**n``, the same at any rate and temperature.

    Parameters
    ----------
    yield_strength : float
        ``sigma_y``, MPa.
    hardening_constant : float
        ``K``, MPa.
    hardening_exponent : float
        ``n``.

    Raises
    ------
    ValueError
        If ``sigma_y`` or ``n`` is not positive, or ``K`` is negative.

    Examples
    --------
    >>> PowerLaw(300.0, 1000.0, 0.5).at_point(0.04, 1000.0, 0.0)
    500.0
    """

    yield_strength: float
    hardening_constant: float
    hardening_exponent: float

    def __post_init__(self) -> None:
        if not (self.yield_strength > 0.0 and self.hardening_exponent > 0.0
                and self.hardening_constant >= 0.0):
            raise ValueError(
                "a power law needs a positive yield strength and exponent and "
                f"a hardening constant of at least zero, got {self}"
            )

    def at_point(self, eps: float, edot: float, Tstar: float) -> float:
        """See :meth:`StressSource.at_point`."""
        return float(self.at_points(eps, edot, Tstar))

    def at_points(
        self, eps: np.ndarray, edot: np.ndarray, Tstar: np.ndarray,
    ) -> np.ndarray:
        """See :meth:`StressSource.at_points`."""
        eps, _, _ = np.broadcast_arrays(eps, edot, Tstar)
        return (
            self.yield_strength
            + self.hardening_constant
            * np.maximum(eps, 0.0) ** self.hardening_exponent
        )
